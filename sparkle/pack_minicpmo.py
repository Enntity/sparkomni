#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Streaming `.glit` v1 packer for MiniCPM-o 5.5 (`openbmb/MiniCPM-o-5_5`) in Glitter (SM121).

Produces a self-contained, zero-copy 256B-aligned `.sparkle` bundle (`sparkle.json` +
`minicpmo-5.5.glit` + tokenizer assets + optional `dspark.safetensors` + optional
`token2wav/` vocoder assets):

  - Streams the 16 BF16 safetensors shards layer-by-layer (low peak RAM, GPU-accelerated
    NVFP4 E2M1 block-16 & MXFP8 E4M3/UE8M0 block-32 quantization when PyTorch CUDA is
    available, fast NumPy fallback).
  - LLM Backbone (`qwen3_5_moe_text`, 40L = 30 GDN + 10 gated FullAttn, 256E top-8 MoE):
      * All 40L x 256E routed MoE experts quantized to SM121 `NVFP4_E2M1` + block-16 `UE4M3`
        scales + per-expert `weight_scale_2`.
      * Dense projections & shared experts packed in SM121 `NVFP4_E2M1` (for low-latency
        decode `n <= 32`) AND native SM121 `MXFP8` (`E4M3FN` + block-32 `UE8M0` scales,
        default `--prefill-mxfp8`, `+1.35 GiB`) for high-fidelity prefill (`n > 32`):
          - GDN: `qkvz = concat([in_proj_qkv(8192), in_proj_z(4096)])` -> `[12288, 2048]`
          - GDN: `ba_w` `[64, 2048]` BF16 pre-interleaved in groups of `vpg=2` (`[b0,b1,a0,a1,...]`)
          - GDN: `out = out_proj` `[2048, 4096]`
          - FullAttn: `qkv = concat([q_proj(8192), k_proj(512), v_proj(512)])` -> `[9216, 2048]`
          - FullAttn: `o = o_proj` `[2048, 4096]`
          - Shared expert: `sh_gate` `[512, 2048]`, `sh_up` `[512, 2048]`, `sh_down` `[2048, 512]`
            (plus concatenated `sh_gate_up` `[1024, 2048]` in MXFP8 for single-GEMM prefill)
      * `lm_head`: per-row FP8 E4M3 (`0.47 GiB`, default) or BF16 (`--bf16-lm-head`).
      * Sensitive parameters kept exact BF16 / F32: `embed_tokens`, offset-1 RMSNorms,
        `q_norm`, `k_norm`, `gdn.norm`, `gdn.conv_w`, `gdn.a_log` (F32), `gdn.dt_bias` (F32),
        `moe.router`, `moe.shared_gate_w`.
  - Omnimodal Submodules (all optional via `--no-audio`, `--no-vision`, `--no-tts`):
      * `apm.*` + `audio_projection_layer.*`: 24L Whisper-Medium streaming audio encoder (BF16).
      * `vpm.*` + `resampler.*`: 27L MiniCPMV4_7 SigLIP + Layer-6 `vit_merger` + Resampler (BF16).
      * `tts.*`: 20L Llama-768 acoustic LM with weight-norm folded `head_code.0` (BF16).
  - Supports `--augment-glit` to append native MXFP8 dense+shared tensors to an existing
    verified `.glit` pack (preserving all non-MXFP8 tensors byte-for-byte) using either a
    local BF16 checkpoint (`--model-dir`) or HTTP Range streaming from a pinned HF revision
    (`--hf-repo` + `--hf-rev`).
"""

from __future__ import annotations

import argparse
import json
import mmap
import shutil
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

MAGIC = b"GLITTER\x00"
GLIT_VERSION = 1
ALIGN = 256
MAX_NAME_LEN = 96

DTYPE_F32 = 0
DTYPE_BF16 = 1
DTYPE_FP8_E4M3 = 2
DTYPE_NVFP4_E2M1 = 3
DTYPE_I32 = 4

MODEL_KIND_LLM = 0

_E4M3_MAX = 448.0
_E2M1_MAX = 6.0


def align_up(v: int, a: int = ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


class StreamingGlitWriter:
    """Streams 256B-aligned `.glit` v1 tensors straight to disk without buffering multi-GB packs."""

    def __init__(self, out_path: Path, model_kind: int, metadata: dict, max_tensors: int = 4096):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.model_kind = model_kind
        self.meta_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
        self.max_tensors = max_tensors
        self.header_size = 64
        self.desc_size = 160
        self.data_offset = align_up(
            self.header_size + max_tensors * self.desc_size + len(self.meta_bytes), ALIGN
        )
        self.descs: list[tuple[str, int, tuple[int, ...], int, int, float]] = []
        self.rel_off = 0
        self.f = self.out_path.open("wb")
        self.f.seek(self.data_offset)

    def add(
        self,
        name: str,
        dtype_id: int,
        shape: tuple[int, ...],
        raw: bytes | memoryview,
        tensor_scale: float = 1.0,
    ) -> None:
        nb = name.encode("utf-8")
        if not nb or len(nb) >= MAX_NAME_LEN:
            raise ValueError(f"bad tensor name length: {name!r}")
        if len(shape) > 4:
            raise ValueError(f"rank > 4 unsupported: {name!r} {shape}")
        if len(self.descs) >= self.max_tensors:
            raise RuntimeError(f"exceeded max_tensors={self.max_tensors}")
        buf = memoryview(raw).cast("B")
        nbytes = len(buf)
        self.descs.append((name, dtype_id, shape, self.rel_off, nbytes, float(tensor_scale)))
        self.f.write(buf)
        pad = align_up(nbytes, ALIGN) - nbytes
        if pad:
            self.f.write(b"\x00" * pad)
        self.rel_off = align_up(self.rel_off + nbytes, ALIGN)

    def add_from_file(
        self,
        name: str,
        dtype_id: int,
        shape: tuple[int, ...],
        src_file,
        src_offset: int,
        nbytes: int,
        tensor_scale: float = 1.0,
    ) -> None:
        nb = name.encode("utf-8")
        if not nb or len(nb) >= MAX_NAME_LEN:
            raise ValueError(f"bad tensor name length: {name!r}")
        if len(shape) > 4:
            raise ValueError(f"rank > 4 unsupported: {name!r} {shape}")
        if len(self.descs) >= self.max_tensors:
            raise RuntimeError(f"exceeded max_tensors={self.max_tensors}")
        self.descs.append((name, dtype_id, shape, self.rel_off, nbytes, float(tensor_scale)))
        src_file.seek(src_offset)
        rem = nbytes
        while rem > 0:
            chunk = src_file.read(min(rem, 8 << 20))
            if not chunk:
                raise EOFError(f"Unexpected EOF copying {name}")
            self.f.write(chunk)
            rem -= len(chunk)
        pad = align_up(nbytes, ALIGN) - nbytes
        if pad:
            self.f.write(b"\x00" * pad)
        self.rel_off = align_up(self.rel_off + nbytes, ALIGN)

    def finish(self) -> int:
        dir_bytes = len(self.descs) * self.desc_size
        meta_offset = self.header_size + dir_bytes if self.meta_bytes else 0
        header = struct.pack(
            "<8sIIQQQQB15x",
            MAGIC,
            GLIT_VERSION,
            0,
            len(self.descs),
            self.data_offset,
            meta_offset,
            len(self.meta_bytes),
            self.model_kind,
        )
        desc_buf = bytearray()
        for name, dt, shape, off, sz, sc in self.descs:
            padded = list(shape) + [0] * (4 - len(shape))
            desc_buf += struct.pack(
                f"<{MAX_NAME_LEN}sBB6x4QQQfI",
                name.encode("utf-8").ljust(MAX_NAME_LEN, b"\x00"),
                dt,
                len(shape),
                padded[0],
                padded[1],
                padded[2],
                padded[3],
                off,
                sz,
                sc,
                0,
            )
        self.f.seek(0)
        self.f.write(header)
        self.f.write(desc_buf)
        if self.meta_bytes:
            self.f.write(self.meta_bytes)
        pad = self.data_offset - (self.header_size + dir_bytes + len(self.meta_bytes))
        if pad > 0:
            self.f.write(b"\x00" * pad)
        self.f.flush()
        total = self.data_offset + self.rel_off
        self.f.close()
        return total


def read_glit_index(path: Path):
    """Parse `.glit` v1 header, tensor directory, and JSON metadata."""
    with path.open("rb") as f:
        hdr = f.read(64)
        magic, ver, _flags, n_tensors, data_off, meta_off, meta_len, model_kind = struct.unpack(
            "<8sIIQQQQB15x", hdr
        )
        if magic != MAGIC or ver != GLIT_VERSION:
            raise ValueError(f"Unsupported .glit file {path}: magic={magic!r} ver={ver}")
        descs = []
        raw_dir = f.read(n_tensors * 160)
        for i in range(n_tensors):
            rec = struct.unpack_from(f"<{MAX_NAME_LEN}sBB6x4QQQfI", raw_dir, i * 160)
            name = rec[0].split(b"\x00", 1)[0].decode("utf-8")
            dt = rec[1]
            ndim = rec[2]
            shape = tuple(rec[3 : 3 + ndim])
            rel_off, nbytes, tscale = rec[7], rec[8], rec[9]
            descs.append((name, dt, shape, rel_off, nbytes, tscale))
        meta = {}
        if meta_len > 0:
            f.seek(meta_off)
            meta = json.loads(f.read(meta_len).decode("utf-8"))
        return model_kind, data_off, meta, descs


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_rtne(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    u = u + np.uint32(0x7FFF) + lsb
    return (u >> 16).astype(np.uint16)


def f32_to_e4m3_np(x: np.ndarray) -> np.ndarray:
    """Exact IEEE FP8 E4M3FN encoding (max finite 448.0)."""
    scaled = np.clip(x.astype(np.float32, copy=False), -448.0, 448.0)
    sign = (scaled < 0.0).astype(np.uint8) << 7
    ax = np.abs(scaled)
    u = ax.view(np.uint32)
    f_exp = ((u >> 23) & 0xFF).astype(np.int32) - 127
    f_man = (u & 0x7FFFFF).astype(np.uint32)

    out = np.zeros(ax.shape, dtype=np.uint8)
    norm_mask = f_exp >= -6
    if np.any(norm_mask):
        e = f_exp[norm_mask] + 7
        m_full = f_man[norm_mask]
        round_bit = (m_full >> 19) & 1
        sticky = (m_full & 0x7FFFF) != 0
        lsb = (m_full >> 20) & 1
        m = (m_full >> 20) + (round_bit & (sticky | lsb))
        carry = m >= 8
        e = np.where(carry, e + 1, e)
        m = np.where(carry, 0, m)
        over = (e > 15) | ((e == 15) & (m >= 7))
        e = np.where(over, 15, e)
        m = np.where(over, 6, m)
        out[norm_mask] = (e.astype(np.uint8) << 3) | m.astype(np.uint8)

    sub_mask = (~norm_mask) & (ax > 0.0)
    if np.any(sub_mask):
        q = np.clip(np.rint(ax[sub_mask] * 512.0).astype(np.int32), 0, 8)
        out[sub_mask] = np.where(q == 8, np.uint8(0x08), q.astype(np.uint8))

    return np.where(out == 0, np.uint8(0), out | sign)


def e4m3_to_f32_np(u8: np.ndarray) -> np.ndarray:
    """Exact IEEE FP8 E4M3FN decode to float32."""
    s = np.where((u8 & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    e = ((u8 >> 3) & 0x0F).astype(np.int32)
    m = (u8 & 0x07).astype(np.float32)
    sub = e == 0
    val = np.where(sub, (m / 8.0) * (2.0 ** -6), (1.0 + m / 8.0) * np.ldexp(np.ones_like(m), e - 7))
    return s * val


def quantize_rowwise_fp8(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric FP8 E4M3 quantization."""
    amax = np.max(np.abs(w_f32), axis=1).astype(np.float32)
    row_scale = np.where(amax > 0.0, amax / 448.0, 1.0).astype(np.float32)
    inv_scale = np.divide(448.0, amax, out=np.zeros_like(amax), where=amax > 0.0)[:, None]
    return f32_to_e4m3_np(w_f32 * inv_scale), row_scale


def quantize_mxfp8_block32_np(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [N, K] (K % 32 == 0) to OCP MXFP8 (E4M3FN + ceiling-pow2 UE8M0 block-32 scales)."""
    N, K = w_f32.shape
    assert K % 32 == 0, f"K={K} must be divisible by 32"
    blocks = w_f32.reshape(N, K // 32, 32)
    amax = np.max(np.abs(blocks), axis=-1).astype(np.float32)
    u = np.ascontiguousarray(amax * np.float32(1.0 / 448.0), dtype=np.float32).view(np.uint32)
    eb = ((u + np.uint32(0x007FFFFF)) >> np.uint32(23)) & np.uint32(0xFF)
    eb = np.where(amax > 0.0, np.clip(eb, 1, 253), np.uint32(127)).astype(np.uint32)
    inv_s = np.where(
        amax > 0.0,
        ((np.uint32(254) - eb) << np.uint32(23)).view(np.float32),
        np.float32(0.0),
    )
    q = f32_to_e4m3_np(blocks * inv_s[..., None]).reshape(N, K)
    return np.ascontiguousarray(q), np.ascontiguousarray(eb.astype(np.uint8))


def quantize_mxfp8_block32_torch(w_u16: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    """GPU-accelerated MXFP8 block-32 quantization (exact match to SM121 cuBLASLt VEC32_UE8M0)."""
    t = torch.from_numpy(w_u16).view(torch.bfloat16).to(device=device).float()
    N, K = t.shape
    assert K % 32 == 0, f"K={K} must be divisible by 32"
    blocks = t.reshape(N, K // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    u = (amax * (1.0 / 448.0)).view(torch.int32)
    eb = ((u + 0x007FFFFF) >> 23) & 0xFF
    eb = torch.where(amax > 0.0, eb.clamp(1, 253), torch.full_like(eb, 127))
    inv_s = torch.where(
        amax > 0.0,
        ((254 - eb) << 23).to(torch.int32).view(torch.float32),
        torch.zeros_like(amax),
    )
    q = (blocks * inv_s.unsqueeze(-1)).to(torch.float8_e4m3fn).view(torch.uint8).reshape(N, K)
    return q.contiguous().cpu().numpy(), eb.to(torch.uint8).contiguous().cpu().numpy()


def quantize_mxfp8_2d(w_u16: np.ndarray, device: str | None) -> tuple[np.ndarray, np.ndarray]:
    if device is not None and HAS_TORCH:
        return quantize_mxfp8_block32_torch(w_u16, device)
    return quantize_mxfp8_block32_np(bf16_to_f32(w_u16))


def quantize_nvfp4_block16_np(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Quantize [..., N, K] (K % 16 == 0) to NVFP4_E2M1 + UE4M3 block-16 scales + scalar s2."""
    orig_shape = w_f32.shape
    K = orig_shape[-1]
    assert K % 16 == 0, f"K={K} must be divisible by 16"
    amax_global = float(np.max(np.abs(w_f32)))
    if amax_global == 0.0:
        q = np.zeros((*orig_shape[:-1], K // 2), dtype=np.uint8)
        s = np.zeros((*orig_shape[:-1], K // 16), dtype=np.uint8)
        return q, s, 1.0

    s2 = np.float32(amax_global / (_E4M3_MAX * _E2M1_MAX))
    inv_s2_6 = np.float32(1.0 / (float(s2) * _E2M1_MAX))
    blocks = w_f32.reshape(*orig_shape[:-1], K // 16, 16)
    blk_amax = np.max(np.abs(blocks), axis=-1)
    sf_f32 = np.minimum(blk_amax * inv_s2_6, np.float32(_E4M3_MAX))
    sf_u8 = f32_to_e4m3_np(sf_f32)
    sf_dec = e4m3_to_f32_np(sf_u8) * s2
    inv_dec = np.where(sf_dec > 0.0, 1.0 / sf_dec, 0.0)[..., None]

    normed = blocks * inv_dec
    ax = np.abs(normed)
    codes = np.zeros(ax.shape, dtype=np.uint8)
    codes += (ax > 0.25).astype(np.uint8)
    codes += (ax >= 0.75).astype(np.uint8)
    codes += (ax > 1.25).astype(np.uint8)
    codes += (ax >= 1.75).astype(np.uint8)
    codes += (ax > 2.50).astype(np.uint8)
    codes += (ax >= 3.50).astype(np.uint8)
    codes += (ax > 5.00).astype(np.uint8)
    sign_bit = ((normed < 0.0) & (codes != 0)).astype(np.uint8) << 3
    nib = (codes | sign_bit).reshape(*orig_shape[:-1], K // 2, 2)
    packed = (nib[..., 0] | (nib[..., 1] << 4)).astype(np.uint8)
    return np.ascontiguousarray(packed), np.ascontiguousarray(sf_u8), float(s2)


def quantize_nvfp4_block16_torch(w_u16: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray, float]:
    """GPU-accelerated NVFP4 block-16 quantization (exact match to SM121 E2M1/E4M3)."""
    t_bf16 = torch.from_numpy(w_u16).view(torch.bfloat16).to(device=device)
    t = t_bf16.float()
    orig_shape = tuple(t.shape)
    K = orig_shape[-1]
    assert K % 16 == 0
    amax_global = float(t.abs().max().item())
    if amax_global == 0.0:
        q = np.zeros((*orig_shape[:-1], K // 2), dtype=np.uint8)
        s = np.zeros((*orig_shape[:-1], K // 16), dtype=np.uint8)
        return q, s, 1.0

    s2 = amax_global / (_E4M3_MAX * _E2M1_MAX)
    blocks = t.reshape(*orig_shape[:-1], K // 16, 16)
    blk_amax = blocks.abs().amax(dim=-1)
    sf_fp8 = torch.clamp(blk_amax / (s2 * _E2M1_MAX), max=_E4M3_MAX).to(torch.float8_e4m3fn)
    sf_dec = sf_fp8.float() * s2
    inv_dec = torch.where(sf_dec > 0.0, 1.0 / sf_dec, torch.zeros_like(sf_dec)).unsqueeze(-1)

    normed = blocks * inv_dec
    ax = normed.abs()
    codes = torch.zeros_like(ax, dtype=torch.uint8)
    codes += (ax > 0.25).to(torch.uint8)
    codes += (ax >= 0.75).to(torch.uint8)
    codes += (ax > 1.25).to(torch.uint8)
    codes += (ax >= 1.75).to(torch.uint8)
    codes += (ax > 2.50).to(torch.uint8)
    codes += (ax >= 3.50).to(torch.uint8)
    codes += (ax > 5.00).to(torch.uint8)
    sign_bit = ((normed < 0.0) & (codes != 0)).to(torch.uint8) << 3
    nib = (codes | sign_bit).reshape(*orig_shape[:-1], K // 2, 2)
    packed = (nib[..., 0] | (nib[..., 1] << 4)).contiguous().cpu().numpy()
    sf_u8 = sf_fp8.view(torch.uint8).contiguous().cpu().numpy()
    return packed, sf_u8, float(s2)


def quantize_nvfp4_2d(w_u16: np.ndarray, device: str | None) -> tuple[np.ndarray, np.ndarray, float]:
    if device is not None and HAS_TORCH:
        return quantize_nvfp4_block16_torch(w_u16, device)
    return quantize_nvfp4_block16_np(bf16_to_f32(w_u16))


def quantize_nvfp4_experts_3d(
    w_u16: np.ndarray, device: str | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize [E, N, K] BF16 experts with per-expert scalar `s2[E]`."""
    E, N, K = w_u16.shape
    q_all = np.empty((E, N, K // 2), dtype=np.uint8)
    s_all = np.empty((E, N, K // 16), dtype=np.uint8)
    s2_all = np.empty((E,), dtype=np.float32)

    if device is not None and HAS_TORCH:
        chunk = 32
        for e0 in range(0, E, chunk):
            e1 = min(E, e0 + chunk)
            t = torch.from_numpy(w_u16[e0:e1]).view(torch.bfloat16).to(device=device).float()
            amax = t.abs().amax(dim=(1, 2))
            s2 = torch.where(amax > 0.0, amax / (_E4M3_MAX * _E2M1_MAX), torch.ones_like(amax))
            blocks = t.reshape(e1 - e0, N, K // 16, 16)
            blk_amax = blocks.abs().amax(dim=-1)
            sf_fp8 = torch.clamp(
                blk_amax / (s2[:, None, None] * _E2M1_MAX), max=_E4M3_MAX
            ).to(torch.float8_e4m3fn)
            sf_dec = sf_fp8.float() * s2[:, None, None]
            inv_dec = torch.where(sf_dec > 0.0, 1.0 / sf_dec, torch.zeros_like(sf_dec)).unsqueeze(-1)
            normed = blocks * inv_dec
            ax = normed.abs()
            codes = torch.zeros_like(ax, dtype=torch.uint8)
            codes += (ax > 0.25).to(torch.uint8)
            codes += (ax >= 0.75).to(torch.uint8)
            codes += (ax > 1.25).to(torch.uint8)
            codes += (ax >= 1.75).to(torch.uint8)
            codes += (ax > 2.50).to(torch.uint8)
            codes += (ax >= 3.50).to(torch.uint8)
            codes += (ax > 5.00).to(torch.uint8)
            sign_bit = ((normed < 0.0) & (codes != 0)).to(torch.uint8) << 3
            nib = (codes | sign_bit).reshape(e1 - e0, N, K // 2, 2)
            q_all[e0:e1] = (nib[..., 0] | (nib[..., 1] << 4)).contiguous().cpu().numpy()
            s_all[e0:e1] = sf_fp8.view(torch.uint8).contiguous().cpu().numpy()
            s2_all[e0:e1] = s2.cpu().numpy()
    else:
        for e in range(E):
            q, s, s2 = quantize_nvfp4_block16_np(bf16_to_f32(w_u16[e]))
            q_all[e] = q
            s_all[e] = s
            s2_all[e] = s2
    return q_all, s_all, s2_all


class SafetensorsStore:
    def __init__(self, model_dir: Path):
        self.files: dict[str, tuple[object, mmap.mmap, int, dict]] = {}
        self.weight_map: dict[str, str] = {}
        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.exists():
            idx = json.loads(idx_path.read_text())["weight_map"]
            self.weight_map = dict(idx)
            sf_names = sorted(set(idx.values()))
        else:
            sf_names = sorted(p.name for p in model_dir.glob("*.safetensors"))
            if not sf_names:
                raise FileNotFoundError(f"No safetensors found in {model_dir}")
        for sf_name in sf_names:
            p = model_dir / sf_name
            f = p.open("rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            hdr_len = struct.unpack("<Q", mm[:8])[0]
            hdr = json.loads(mm[8 : 8 + hdr_len])
            self.files[sf_name] = (f, mm, 8 + hdr_len, hdr)
            if not idx_path.exists():
                for k in hdr:
                    if k != "__metadata__":
                        self.weight_map[k] = sf_name

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def _loc(self, name: str) -> tuple[mmap.mmap, int, int, list[int], str]:
        sf = self.weight_map[name]
        _, mm, base, hdr = self.files[sf]
        meta = hdr[name]
        lo, hi = meta["data_offsets"]
        return mm, base + lo, hi - lo, meta["shape"], meta["dtype"]

    def view_bytes(self, name: str) -> tuple[memoryview, list[int], str]:
        mm, off, nbytes, shape, dtype = self._loc(name)
        return memoryview(mm)[off : off + nbytes], shape, dtype

    def as_bf16_u16(self, name: str) -> np.ndarray:
        mm, off, nbytes, shape, dtype = self._loc(name)
        if dtype == "BF16":
            return np.frombuffer(mm, dtype=np.uint16, count=nbytes // 2, offset=off).reshape(shape).copy()
        if dtype == "F32":
            arr = np.frombuffer(mm, dtype=np.float32, count=nbytes // 4, offset=off).reshape(shape)
            return f32_to_bf16_rtne(arr)
        if dtype == "F16":
            arr = np.frombuffer(mm, dtype=np.float16, count=nbytes // 2, offset=off).reshape(shape).astype(np.float32)
            return f32_to_bf16_rtne(arr)
        raise ValueError(f"Unsupported dtype {dtype} for {name}")

    def as_f32(self, name: str) -> np.ndarray:
        mm, off, nbytes, shape, dtype = self._loc(name)
        if dtype == "F32":
            return np.frombuffer(mm, dtype=np.float32, count=nbytes // 4, offset=off).reshape(shape).copy()
        if dtype == "BF16":
            u16 = np.frombuffer(mm, dtype=np.uint16, count=nbytes // 2, offset=off).reshape(shape)
            return bf16_to_f32(u16)
        if dtype == "F16":
            return np.frombuffer(mm, dtype=np.float16, count=nbytes // 2, offset=off).reshape(shape).astype(np.float32)
        raise ValueError(f"Unsupported dtype {dtype} for {name}")

    def close(self) -> None:
        for f, mm, _, _ in self.files.values():
            mm.close()
            f.close()


class HfRangeSafetensorsStore:
    """Fetches only requested BF16 tensors from a pinned HF revision via HTTP Range requests."""

    def __init__(self, repo: str, rev: str):
        self.base_url = f"https://huggingface.co/{repo}/resolve/{rev}"
        idx_raw = self._fetch_url(f"{self.base_url}/model.safetensors.index.json")
        self.weight_map: dict[str, str] = json.loads(idx_raw)["weight_map"]
        self.cfg: dict = json.loads(self._fetch_url(f"{self.base_url}/config.json"))
        self._shard_hdrs: dict[str, tuple[int, dict]] = {}

    @staticmethod
    def _fetch_url(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        cmd = ["curl", "-fsSL", "--retry", "5", "--retry-delay", "2", "--max-time", "300"]
        if byte_range is not None:
            cmd += ["-r", f"{byte_range[0]}-{byte_range[1]}"]
        cmd.append(url)
        res = subprocess.run(cmd, check=True, stdout=subprocess.PIPE)
        if byte_range is not None:
            expected = byte_range[1] - byte_range[0] + 1
            if len(res.stdout) != expected:
                raise RuntimeError(f"Range fetch size mismatch for {url}: got {len(res.stdout)} != {expected}")
        return res.stdout

    def _get_hdr(self, shard: str) -> tuple[int, dict]:
        if shard not in self._shard_hdrs:
            url = f"{self.base_url}/{shard}"
            b8 = self._fetch_url(url, (0, 7))
            hdr_len = struct.unpack("<Q", b8)[0]
            hdr_raw = self._fetch_url(url, (8, 8 + hdr_len - 1))
            self._shard_hdrs[shard] = (8 + hdr_len, json.loads(hdr_raw))
        return self._shard_hdrs[shard]

    def as_bf16_u16(self, name: str) -> np.ndarray:
        shard = self.weight_map[name]
        base, hdr = self._get_hdr(shard)
        meta = hdr[name]
        assert meta["dtype"] == "BF16", f"Expected BF16 for {name}, got {meta['dtype']}"
        lo, hi = meta["data_offsets"]
        raw = self._fetch_url(f"{self.base_url}/{shard}", (base + lo, base + hi - 1))
        return np.frombuffer(raw, dtype=np.uint16).reshape(meta["shape"]).copy()

    def close(self) -> None:
        pass


def add_bf16_direct(writer: StreamingGlitWriter, st: SafetensorsStore, src: str, dst: str,
                    reshape: tuple[int, ...] | None = None) -> None:
    mv, sh, dt = st.view_bytes(src)
    try:
        out_sh = reshape if reshape is not None else tuple(sh)
        if dt == "BF16":
            writer.add(dst, DTYPE_BF16, out_sh, mv)
        else:
            arr = st.as_bf16_u16(src).reshape(out_sh)
            writer.add(dst, DTYPE_BF16, out_sh, arr.tobytes())
    finally:
        mv.release()


def add_nvfp4_or_bf16(
    writer: StreamingGlitWriter,
    w_u16: np.ndarray,
    dst_prefix: str,
    use_nvfp4: bool,
    device: str | None,
) -> None:
    if not use_nvfp4:
        writer.add(dst_prefix, DTYPE_BF16, tuple(w_u16.shape), np.ascontiguousarray(w_u16).tobytes())
        return
    q, s, s2 = quantize_nvfp4_2d(w_u16, device)
    writer.add(f"{dst_prefix}.q", DTYPE_NVFP4_E2M1, tuple(q.shape), q.tobytes(), tensor_scale=s2)
    writer.add(f"{dst_prefix}.s", DTYPE_FP8_E4M3, tuple(s.shape), s.tobytes(), tensor_scale=s2)


def add_mxfp8(
    writer: StreamingGlitWriter,
    w_u16: np.ndarray,
    dst_prefix: str,
    device: str | None,
) -> None:
    q, s = quantize_mxfp8_2d(w_u16, device)
    writer.add(f"{dst_prefix}.mx8_q", DTYPE_FP8_E4M3, tuple(q.shape), q.tobytes())
    writer.add(f"{dst_prefix}.mx8_s", DTYPE_FP8_E4M3, tuple(s.shape), s.tobytes())


def augment_existing_glit(args: argparse.Namespace, device: str | None) -> None:
    t0 = time.monotonic()
    in_glit = Path(args.augment_glit).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_glit = out_dir / "minicpmo-5.5.glit"
    if out_glit.resolve() == in_glit:
        raise ValueError("--out-dir must not overwrite --augment-glit in place")

    model_kind, data_off, meta, descs = read_glit_index(in_glit)
    meta = dict(meta)
    meta["prefill_mxfp8"] = True

    if args.model_dir:
        src_dir = Path(args.model_dir).resolve()
        cfg = json.loads((src_dir / "config.json").read_text())
        st = SafetensorsStore(src_dir)
    else:
        print(f"[pack_minicpmo] Streaming BF16 dense+shared tensors from {args.hf_repo}@{args.hf_rev}",
              flush=True)
        st = HfRangeSafetensorsStore(args.hf_repo, args.hf_rev)
        cfg = st.cfg

    num_layers = int(cfg["num_hidden_layers"])
    layer_types = cfg["layer_types"]

    kept = [d for d in descs if not (d[0].endswith(".mx8_q") or d[0].endswith(".mx8_s"))]
    max_t = max(4096, len(kept) + num_layers * 8 + 64)
    writer = StreamingGlitWriter(out_glit, model_kind, meta, max_tensors=max_t)

    print(f"[pack_minicpmo] Copying {len(kept)} base tensors from {in_glit}...", flush=True)
    with in_glit.open("rb") as src_f:
        for name, dt, shape, rel_off, nbytes, tscale in kept:
            writer.add_from_file(name, dt, shape, src_f, data_off + rel_off, nbytes, tscale)
    print(f"[pack_minicpmo] Base copy done in {time.monotonic() - t0:.1f}s "
          f"({writer.rel_off / (1024**3):.2f} GiB). Appending MXFP8 dense+shared...", flush=True)

    for i in range(num_layers):
        lt0 = time.monotonic()
        lp = f"llm.model.layers.{i}"
        dp = f"L{i}"
        is_full = (layer_types[i] == "full_attention")

        if not is_full:
            qkv_u16 = st.as_bf16_u16(f"{lp}.linear_attn.in_proj_qkv.weight")
            z_u16 = st.as_bf16_u16(f"{lp}.linear_attn.in_proj_z.weight")
            add_mxfp8(writer, np.concatenate([qkv_u16, z_u16], axis=0), f"{dp}.gdn.qkvz", device)
            del qkv_u16, z_u16
            add_mxfp8(writer, st.as_bf16_u16(f"{lp}.linear_attn.out_proj.weight"), f"{dp}.gdn.out", device)
        else:
            q_u16 = st.as_bf16_u16(f"{lp}.self_attn.q_proj.weight")
            k_u16 = st.as_bf16_u16(f"{lp}.self_attn.k_proj.weight")
            v_u16 = st.as_bf16_u16(f"{lp}.self_attn.v_proj.weight")
            add_mxfp8(writer, np.concatenate([q_u16, k_u16, v_u16], axis=0), f"{dp}.attn.qkv", device)
            del q_u16, k_u16, v_u16
            add_mxfp8(writer, st.as_bf16_u16(f"{lp}.self_attn.o_proj.weight"), f"{dp}.attn.o", device)

        sh_g = st.as_bf16_u16(f"{lp}.mlp.shared_expert.gate_proj.weight")
        sh_u = st.as_bf16_u16(f"{lp}.mlp.shared_expert.up_proj.weight")
        add_mxfp8(writer, np.concatenate([sh_g, sh_u], axis=0), f"{dp}.moe.sh_gate_up", device)
        del sh_g, sh_u
        add_mxfp8(writer, st.as_bf16_u16(f"{lp}.mlp.shared_expert.down_proj.weight"),
                  f"{dp}.moe.sh_down", device)

        if (i + 1) % 5 == 0 or i == 0 or i == num_layers - 1:
            print(f"[pack_minicpmo] MXFP8 Layer {i:2d}/{num_layers} ({'Full' if is_full else 'GDN '}) "
                  f"in {time.monotonic() - lt0:.2f}s (total {writer.rel_off / (1024**3):.2f} GiB)",
                  flush=True)

    total_bytes = writer.finish()
    st.close()

    # Copy companion bundle files if augmenting from a sibling .sparkle directory
    src_bundle = in_glit.parent
    for item in src_bundle.iterdir():
        if item.name == "minicpmo-5.5.glit":
            continue
        dst = out_dir / item.name
        if dst.exists():
            continue
        if item.is_dir():
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    print(f"[pack_minicpmo] Augment complete in {time.monotonic() - t0:.1f}s -> {out_glit} "
          f"({total_bytes / (1024**3):.2f} GiB, {len(writer.descs)} tensors)", flush=True)


def pack_minicpmo(args: argparse.Namespace) -> None:
    device = None
    if HAS_TORCH and torch.cuda.is_available() and not args.cpu:
        device = "cuda"
        print(f"[pack_minicpmo] Using GPU quantization on {torch.cuda.get_device_name(0)}", flush=True)
    else:
        print("[pack_minicpmo] Using NumPy CPU quantization", flush=True)

    if args.augment_glit:
        augment_existing_glit(args, device)
        return

    t0 = time.monotonic()
    src_dir = Path(args.model_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((src_dir / "config.json").read_text())
    st = SafetensorsStore(src_dir)

    num_layers = int(cfg["num_hidden_layers"])
    hidden = int(cfg["hidden_size"])
    vocab = int(cfg["vocab_size"])
    nk = int(cfg["linear_num_key_heads"])
    nv = int(cfg["linear_num_value_heads"])
    lin_hd = int(cfg["linear_key_head_dim"])
    nq = int(cfg["num_attention_heads"])
    nkv = int(cfg["num_key_value_heads"])
    attn_hd = int(cfg["head_dim"])
    num_experts = int(cfg["num_experts"])
    top_k = int(cfg["num_experts_per_tok"])
    moe_inter = int(cfg["moe_intermediate_size"])
    shared_inter = int(cfg["shared_expert_intermediate_size"])
    vpg = nv // nk

    use_nvfp4_dense = (args.dense_dtype == "nvfp4")
    use_prefill_mxfp8 = (not args.no_prefill_mxfp8) and use_nvfp4_dense
    use_fp8_lm_head = not args.bf16_lm_head
    include_audio = (not args.no_audio) and st.has("apm.conv1.weight")
    include_vision = (not args.no_vision) and st.has("vpm.embeddings.patch_embedding.weight")
    include_tts = (not args.no_tts) and st.has("tts.emb_code.0.weight")

    meta = {
        "arch": "minicpmo",
        "version": str(cfg.get("version", "5.5")),
        "text_model_type": str(cfg.get("text_model_type", "qwen3_5_moe_text")),
        "num_hidden_layers": num_layers,
        "hidden_size": hidden,
        "vocab_size": vocab,
        "bos_token_id": int(cfg.get("bos_token_id", 248045)),
        "eos_token_id": int(cfg.get("eos_token_id", 248046)),
        "pad_token_id": int(cfg.get("pad_token_id", 248044)),
        "linear_num_key_heads": nk,
        "linear_num_value_heads": nv,
        "linear_head_dim": lin_hd,
        "linear_conv_kernel": int(cfg.get("linear_conv_kernel_dim", 4)),
        "num_attention_heads": nq,
        "num_key_value_heads": nkv,
        "attn_head_dim": attn_hd,
        "attn_rotary_dim": int(round(attn_hd * float(cfg.get("partial_rotary_factor", 0.25)))),
        "rope_theta": float(cfg.get("rope_parameters", {}).get("rope_theta", 10000000.0)),
        "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-6)),
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "moe_intermediate_size": moe_inter,
        "shared_expert_intermediate_size": shared_inter,
        "dense_dtype": "nvfp4" if use_nvfp4_dense else "bf16",
        "prefill_mxfp8": use_prefill_mxfp8,
        "lm_head_dtype": "fp8_e4m3_rowwise" if use_fp8_lm_head else "bf16",
        "has_audio": include_audio,
        "has_vision": include_vision,
        "has_tts": include_tts,
        "duplex_slot_protocol": bool(cfg.get("duplex_slot_protocol", True)),
    }

    glit_path = out_dir / "minicpmo-5.5.glit"
    writer = StreamingGlitWriter(glit_path, MODEL_KIND_LLM, meta, max_tensors=4096)

    # 1. Embeddings, final norm, and LM head
    print("[pack_minicpmo] Packing embed_tokens, final_norm, lm_head...", flush=True)
    add_bf16_direct(writer, st, "llm.model.embed_tokens.weight", "embed_tokens")
    add_bf16_direct(writer, st, "llm.model.norm.weight", "final_norm")
    if use_fp8_lm_head:
        if device is not None and HAS_TORCH:
            lm_u16 = st.as_bf16_u16("llm.lm_head.weight")
            V, H_lm = lm_u16.shape
            w_fp8 = np.empty((V, H_lm), dtype=np.uint8)
            rs_np = np.empty((V,), dtype=np.float32)
            for r0 in range(0, V, 16384):
                r1 = min(V, r0 + 16384)
                w_t = torch.from_numpy(lm_u16[r0:r1]).view(torch.bfloat16).to(device).float()
                amax = w_t.abs().amax(dim=1)
                rscale = torch.where(amax > 0.0, amax / 448.0, torch.ones_like(amax))
                inv = torch.where(amax > 0.0, 448.0 / amax, torch.zeros_like(amax)).unsqueeze(1)
                w_fp8[r0:r1] = torch.clamp(w_t * inv, -448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
                rs_np[r0:r1] = rscale.cpu().numpy().astype(np.float32)
                del w_t, amax, rscale, inv
            del lm_u16
            torch.cuda.empty_cache()
        else:
            w_fp8, rs_np = quantize_rowwise_fp8(st.as_f32("llm.lm_head.weight"))
        writer.add("lm_head.w", DTYPE_FP8_E4M3, tuple(w_fp8.shape), np.ascontiguousarray(w_fp8).tobytes())
        writer.add("lm_head.s", DTYPE_F32, tuple(rs_np.shape), np.ascontiguousarray(rs_np).tobytes())
    else:
        add_bf16_direct(writer, st, "llm.lm_head.weight", "lm_head")

    # 2. All 40 Transformer layers
    layer_types = cfg["layer_types"]
    for i in range(num_layers):
        lt0 = time.monotonic()
        lp = f"llm.model.layers.{i}"
        dp = f"L{i}"
        is_full = (layer_types[i] == "full_attention")

        add_bf16_direct(writer, st, f"{lp}.input_layernorm.weight", f"{dp}.input_norm")
        add_bf16_direct(writer, st, f"{lp}.post_attention_layernorm.weight", f"{dp}.post_attn_norm")

        if not is_full:
            qkv_u16 = st.as_bf16_u16(f"{lp}.linear_attn.in_proj_qkv.weight")
            z_u16 = st.as_bf16_u16(f"{lp}.linear_attn.in_proj_z.weight")
            qkvz_u16 = np.concatenate([qkv_u16, z_u16], axis=0)
            add_nvfp4_or_bf16(writer, qkvz_u16, f"{dp}.gdn.qkvz", use_nvfp4_dense, device)
            if use_prefill_mxfp8:
                add_mxfp8(writer, qkvz_u16, f"{dp}.gdn.qkvz", device)
            del qkv_u16, z_u16, qkvz_u16

            b_u16 = st.as_bf16_u16(f"{lp}.linear_attn.in_proj_b.weight")
            a_u16 = st.as_bf16_u16(f"{lp}.linear_attn.in_proj_a.weight")
            ba_interleaved = np.empty((2 * nv, hidden), dtype=np.uint16)
            for g in range(nk):
                ba_interleaved[g * 2 * vpg : g * 2 * vpg + vpg] = b_u16[g * vpg : (g + 1) * vpg]
                ba_interleaved[g * 2 * vpg + vpg : (g + 1) * 2 * vpg] = a_u16[g * vpg : (g + 1) * vpg]
            writer.add(f"{dp}.gdn.ba_w", DTYPE_BF16, (2 * nv, hidden), ba_interleaved.tobytes())

            add_bf16_direct(writer, st, f"{lp}.linear_attn.conv1d.weight", f"{dp}.gdn.conv_w",
                            reshape=(2 * nk * lin_hd + nv * lin_hd, 4))
            a_log_f32 = st.as_f32(f"{lp}.linear_attn.A_log")
            dt_bias_f32 = st.as_f32(f"{lp}.linear_attn.dt_bias")
            writer.add(f"{dp}.gdn.a_log", DTYPE_F32, (nv,), np.ascontiguousarray(a_log_f32).tobytes())
            writer.add(f"{dp}.gdn.dt_bias", DTYPE_F32, (nv,), np.ascontiguousarray(dt_bias_f32).tobytes())
            add_bf16_direct(writer, st, f"{lp}.linear_attn.norm.weight", f"{dp}.gdn.norm_w")
            out_u16 = st.as_bf16_u16(f"{lp}.linear_attn.out_proj.weight")
            add_nvfp4_or_bf16(writer, out_u16, f"{dp}.gdn.out", use_nvfp4_dense, device)
            if use_prefill_mxfp8:
                add_mxfp8(writer, out_u16, f"{dp}.gdn.out", device)
            del out_u16
        else:
            q_u16 = st.as_bf16_u16(f"{lp}.self_attn.q_proj.weight")
            k_u16 = st.as_bf16_u16(f"{lp}.self_attn.k_proj.weight")
            v_u16 = st.as_bf16_u16(f"{lp}.self_attn.v_proj.weight")
            qkv_u16 = np.concatenate([q_u16, k_u16, v_u16], axis=0)
            add_nvfp4_or_bf16(writer, qkv_u16, f"{dp}.attn.qkv", use_nvfp4_dense, device)
            if use_prefill_mxfp8:
                add_mxfp8(writer, qkv_u16, f"{dp}.attn.qkv", device)
            del q_u16, k_u16, v_u16, qkv_u16
            add_bf16_direct(writer, st, f"{lp}.self_attn.q_norm.weight", f"{dp}.attn.q_norm")
            add_bf16_direct(writer, st, f"{lp}.self_attn.k_norm.weight", f"{dp}.attn.k_norm")
            o_u16 = st.as_bf16_u16(f"{lp}.self_attn.o_proj.weight")
            add_nvfp4_or_bf16(writer, o_u16, f"{dp}.attn.o", use_nvfp4_dense, device)
            if use_prefill_mxfp8:
                add_mxfp8(writer, o_u16, f"{dp}.attn.o", device)
            del o_u16

        # MoE router + shared expert
        add_bf16_direct(writer, st, f"{lp}.mlp.gate.weight", f"{dp}.moe.router")
        add_bf16_direct(writer, st, f"{lp}.mlp.shared_expert_gate.weight", f"{dp}.moe.sh_gate_w",
                        reshape=(hidden,))
        sh_g_u16 = st.as_bf16_u16(f"{lp}.mlp.shared_expert.gate_proj.weight")
        sh_u_u16 = st.as_bf16_u16(f"{lp}.mlp.shared_expert.up_proj.weight")
        sh_d_u16 = st.as_bf16_u16(f"{lp}.mlp.shared_expert.down_proj.weight")
        add_nvfp4_or_bf16(writer, sh_g_u16, f"{dp}.moe.sh_gate", True, device)
        add_nvfp4_or_bf16(writer, sh_u_u16, f"{dp}.moe.sh_up", True, device)
        add_nvfp4_or_bf16(writer, sh_d_u16, f"{dp}.moe.sh_down", True, device)
        if use_prefill_mxfp8:
            add_mxfp8(writer, np.concatenate([sh_g_u16, sh_u_u16], axis=0),
                      f"{dp}.moe.sh_gate_up", device)
            add_mxfp8(writer, sh_d_u16, f"{dp}.moe.sh_down", device)
        del sh_g_u16, sh_u_u16, sh_d_u16

        # Routed experts [256, 1024, 2048] -> gate [256, 512, 2048], up [256, 512, 2048]
        gu_u16 = st.as_bf16_u16(f"{lp}.mlp.experts.gate_up_proj")
        gate_u16 = np.ascontiguousarray(gu_u16[:, :moe_inter, :])
        up_u16 = np.ascontiguousarray(gu_u16[:, moe_inter:, :])
        del gu_u16
        dn_u16 = st.as_bf16_u16(f"{lp}.mlp.experts.down_proj")

        gq, gs, gs2 = quantize_nvfp4_experts_3d(gate_u16, device)
        del gate_u16
        uq, us, us2 = quantize_nvfp4_experts_3d(up_u16, device)
        del up_u16
        dq, ds, ds2 = quantize_nvfp4_experts_3d(dn_u16, device)
        del dn_u16

        writer.add(f"{dp}.moe.gate.q", DTYPE_NVFP4_E2M1, tuple(gq.shape), gq.tobytes())
        writer.add(f"{dp}.moe.gate.s", DTYPE_FP8_E4M3, tuple(gs.shape), gs.tobytes())
        writer.add(f"{dp}.moe.gate.s2", DTYPE_F32, tuple(gs2.shape), gs2.tobytes())
        writer.add(f"{dp}.moe.up.q", DTYPE_NVFP4_E2M1, tuple(uq.shape), uq.tobytes())
        writer.add(f"{dp}.moe.up.s", DTYPE_FP8_E4M3, tuple(us.shape), us.tobytes())
        writer.add(f"{dp}.moe.up.s2", DTYPE_F32, tuple(us2.shape), us2.tobytes())
        writer.add(f"{dp}.moe.down.q", DTYPE_NVFP4_E2M1, tuple(dq.shape), dq.tobytes())
        writer.add(f"{dp}.moe.down.s", DTYPE_FP8_E4M3, tuple(ds.shape), ds.tobytes())
        writer.add(f"{dp}.moe.down.s2", DTYPE_F32, tuple(ds2.shape), ds2.tobytes())

        if (i + 1) % 5 == 0 or i == 0 or i == num_layers - 1:
            print(f"[pack_minicpmo] Layer {i:2d}/{num_layers} ({'Full' if is_full else 'GDN '}) "
                  f"packed in {time.monotonic() - lt0:.2f}s (total {writer.rel_off / 1e9:.2f} GB)",
                  flush=True)

    # 3. Audio Encoder (Whisper-Medium 24L + MultiModalProjector)
    if include_audio:
        print("[pack_minicpmo] Packing Whisper-Medium audio encoder (apm)...", flush=True)
        for k in sorted(st.weight_map):
            if k.startswith("apm.") or k.startswith("audio_projection_layer."):
                dst = k.replace("audio_projection_layer.", "apm.proj.")
                add_bf16_direct(writer, st, k, dst)

    # 4. Vision Encoder (MiniCPMV4_7 27L SigLIP + vit_merger + resampler)
    if include_vision:
        print("[pack_minicpmo] Packing MiniCPMV4_7 vision encoder (vpm + resampler)...", flush=True)
        for k in sorted(st.weight_map):
            if k.startswith("vpm.") or k.startswith("resampler."):
                add_bf16_direct(writer, st, k, k)

    # 5. TTS Acoustic LM (20L Llama-768, weight-norm folded head_code.0)
    if include_tts:
        print("[pack_minicpmo] Packing MiniCPMTTS 20L Llama-768...", flush=True)
        orig0 = st.as_f32("tts.head_code.0.parametrizations.weight.original0")
        orig1 = st.as_f32("tts.head_code.0.parametrizations.weight.original1")
        norms = np.linalg.norm(orig1, axis=1, keepdims=True)
        folded = orig0 * (orig1 / np.maximum(norms, 1e-12))
        writer.add("tts.head_code.0.weight", DTYPE_BF16, tuple(folded.shape),
                   f32_to_bf16_rtne(folded).tobytes())
        for k in sorted(st.weight_map):
            if k.startswith("tts.") and "parametrizations.weight" not in k:
                add_bf16_direct(writer, st, k, k)

    total_bytes = writer.finish()
    st.close()

    # Copy tokenizer & config assets
    assets: dict[str, str] = {}
    for fname, key in [
        ("tokenizer.json", "tokenizer"),
        ("tokenizer_config.json", "tokenizer_config"),
        ("special_tokens_map.json", "special_tokens"),
        ("chat_template.jinja", "chat_template"),
        ("config.json", "hf_config"),
    ]:
        p = src_dir / fname
        if p.is_file():
            shutil.copy2(p, out_dir / fname)
            assets[key] = fname

    if args.dspark_dir:
        ds_dir = Path(args.dspark_dir).resolve()
        if (ds_dir / "model.safetensors").is_file():
            shutil.copy2(ds_dir / "model.safetensors", out_dir / "dspark.safetensors")
            assets["dspark"] = "dspark.safetensors"
        if (ds_dir / "config.json").is_file():
            shutil.copy2(ds_dir / "config.json", out_dir / "dspark_config.json")
            assets["dspark_config"] = "dspark_config.json"

    t2w_src = Path(args.token2wav_dir).resolve() if args.token2wav_dir else (src_dir / "assets" / "token2wav_causal_vocoder")
    if not args.no_token2wav and t2w_src.is_dir():
        t2w_dst = out_dir / "token2wav"
        if t2w_dst.exists():
            shutil.rmtree(t2w_dst)
        shutil.copytree(t2w_src, t2w_dst)
        assets["token2wav_dir"] = "token2wav"

    manifest = {
        "schema": "glitter.sparkle.v1",
        "name": args.name,
        "arch": "minicpmo",
        "version": "1.1.0",
        "source": "openbmb/MiniCPM-o-5_5",
        "weights": "minicpmo-5.5.glit",
        "assets": assets,
        "options": {
            "max_ctx": int(args.max_ctx),
            "bg_max_ctx": int(args.bg_max_ctx),
            "aux_max_ctx": int(args.aux_max_ctx),
            "prefill_chunk": int(args.prefill_chunk),
            "default_thinking": "false",
        },
        "license": {
            "name": "Apache License 2.0",
            "use": "Commercial and research use allowed under Apache-2.0.",
        },
    }
    (out_dir / "sparkle.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[pack_minicpmo] Done in {time.monotonic() - t0:.1f}s -> {out_dir} "
          f"({total_bytes / (1024**3):.2f} GiB .glit, {len(writer.descs)} tensors)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack MiniCPM-o 5.5 into a Glitter SM121 .sparkle bundle")
    ap.add_argument("--model-dir", default="", help="Path to openbmb/MiniCPM-o-5_5 HF snapshot")
    ap.add_argument("--out-dir", required=True, help="Output .sparkle directory")
    ap.add_argument("--name", default="minicpmo-5.5-nvfp4", help="Pack name in sparkle.json")
    ap.add_argument("--dspark-dir", default="", help="Optional openbmb/MiniCPM-o-5_5-VL-only-DSpark dir")
    ap.add_argument("--token2wav-dir", default="", help="Optional token2wav_causal_vocoder dir")
    ap.add_argument("--dense-dtype", choices=["nvfp4", "bf16"], default="nvfp4")
    ap.add_argument("--no-prefill-mxfp8", action="store_true",
                    help="Omit MXFP8 prefill dense+shared weights (smaller pack, higher NLL drift)")
    ap.add_argument("--bf16-lm-head", action="store_true", help="Keep lm_head in BF16 instead of FP8")
    ap.add_argument("--augment-glit", default="",
                    help="Existing minicpmo-5.5.glit to copy verbatim and append native MXFP8 tensors")
    ap.add_argument("--hf-repo", default="openbmb/MiniCPM-o-5_5",
                    help="HF repo for --augment-glit range streaming when --model-dir is omitted")
    ap.add_argument("--hf-rev", default="22e33b1e4e59ae15bf1ea925605e6c79917dfd32",
                    help="Pinned HF commit SHA for --augment-glit range streaming")
    ap.add_argument("--max-ctx", type=int, default=262144)
    ap.add_argument("--bg-max-ctx", type=int, default=32768)
    ap.add_argument("--aux-max-ctx", type=int, default=16384)
    ap.add_argument("--prefill-chunk", type=int, default=16384)
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--no-tts", action="store_true")
    ap.add_argument("--no-token2wav", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    if not args.model_dir and not args.augment_glit:
        ap.error("--model-dir is required unless --augment-glit is specified")
    pack_minicpmo(args)


if __name__ == "__main__":
    main()

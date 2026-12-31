#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Streaming `.glit` v1 packer for MiniCPM-o 5.5 (`openbmb/MiniCPM-o-5_5`) in Glitter (SM121).

Produces a self-contained, zero-copy 256B-aligned `.sparkle` bundle (`sparkle.json` +
`minicpmo-5.5.glit` + tokenizer assets + optional `dspark.safetensors` + optional
`token2wav/` vocoder assets):

  - Streams the 16 BF16 safetensors shards layer-by-layer (low peak RAM, GPU-accelerated
    NVFP4 E2M1 block-16 quantization when PyTorch CUDA is available, fast NumPy fallback).
  - LLM Backbone (`qwen3_5_moe_text`, 40L = 30 GDN + 10 gated FullAttn, 256E top-8 MoE):
      * All 40L x 256E routed MoE experts quantized to SM121 `NVFP4_E2M1` + block-16 `UE4M3`
        scales + per-expert `weight_scale_2`, split from `experts.gate_up_proj` [256, 1024, 2048]
        and `experts.down_proj` [256, 2048, 512] into contiguous `[256, N, K/2]` tensors ready
        for both SM121 `moe_prefill_w4a4` (96+ TFLOP/s) and persistent `tc3` decode (237 GB/s).
      * Dense projections fused & quantized to SM121 `NVFP4_E2M1` (default) or `BF16`:
          - GDN: `qkvz = concat([in_proj_qkv(8192), in_proj_z(4096)])` -> `[12288, 2048]`
          - GDN: `ba_w` `[64, 2048]` BF16 pre-interleaved in groups of `vpg=2` (`[b0,b1,a0,a1,...]`)
          - GDN: `out = out_proj` `[2048, 4096]`
          - FullAttn: `qkv = concat([q_proj(8192), k_proj(512), v_proj(512)])` -> `[9216, 2048]`
          - FullAttn: `o = o_proj` `[2048, 4096]`
          - Shared expert: `sh_gate` `[512, 2048]`, `sh_up` `[512, 2048]`, `sh_down` `[2048, 512]`
      * `lm_head`: per-row FP8 E4M3 (`0.47 GiB`, default) or BF16 (`--bf16-lm-head`).
      * Sensitive parameters kept exact BF16 / F32: `embed_tokens`, offset-1 RMSNorms,
        `q_norm`, `k_norm`, `gdn.norm`, `gdn.conv_w`, `gdn.a_log` (F32), `gdn.dt_bias` (F32),
        `moe.router`, `moe.shared_gate_w`.
  - Omnimodal Submodules (all optional via `--no-audio`, `--no-vision`, `--no-tts`):
      * `apm.*` + `audio_projection_layer.*`: 24L Whisper-Medium streaming audio encoder (BF16).
      * `vpm.*` + `resampler.*`: 27L MiniCPMV4_7 SigLIP + Layer-6 `vit_merger` + Resampler (BF16).
      * `tts.*`: 20L Llama-768 acoustic LM with weight-norm folded `head_code.0` (BF16).
  - Optional `--dspark-dir`: bundles official `openbmb/MiniCPM-o-5_5-VL-only-DSpark` (`block_size=15`).
  - Optional `--token2wav-dir`: copies/links `assets/token2wav_causal_vocoder/` into bundle.
"""

from __future__ import annotations

import argparse
import json
import mmap
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_avatarlive import (  # noqa: E402
    ALIGN,
    DTYPE_BF16,
    DTYPE_F32,
    DTYPE_FP8_E4M3,
    DTYPE_NVFP4_E2M1,
    MAX_NAME_LEN,
    StreamingGlitWriter,
    align_up,
)

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

MODEL_KIND_LLM = 0

# Exact E2M1 positive representable values: {0, 0.5, 1, 1.5, 2, 3, 4, 6}
_E2M1_THRESH = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
_E4M3_MAX = 448.0
_E2M1_MAX = 6.0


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
    # Round to nearest E2M1 with ties to even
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
        # Process in batches of 32 experts on GPU for blazing-fast packing with low VRAM!
        chunk = 32
        for e0 in range(0, E, chunk):
            e1 = min(E, e0 + chunk)
            t = torch.from_numpy(w_u16[e0:e1]).view(torch.bfloat16).to(device=device).float()
            amax = t.abs().amax(dim=(1, 2))  # [C]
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


def pack_minicpmo(args: argparse.Namespace) -> None:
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
    use_fp8_lm_head = not args.bf16_lm_head
    include_audio = (not args.no_audio) and st.has("apm.conv1.weight")
    include_vision = (not args.no_vision) and st.has("vpm.embeddings.patch_embedding.weight")
    include_tts = (not args.no_tts) and st.has("tts.emb_code.0.weight")

    device = None
    if HAS_TORCH and torch.cuda.is_available() and not args.cpu:
        device = "cuda"
        print(f"[pack_minicpmo] Using GPU quantization on {torch.cuda.get_device_name(0)}", flush=True)
    else:
        print("[pack_minicpmo] Using NumPy CPU quantization", flush=True)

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
            # GDN layer: fuse [in_proj_qkv(8192); in_proj_z(4096)] -> [12288, 2048]
            qkv_u16 = st.as_bf16_u16(f"{lp}.linear_attn.in_proj_qkv.weight")
            z_u16 = st.as_bf16_u16(f"{lp}.linear_attn.in_proj_z.weight")
            qkvz_u16 = np.concatenate([qkv_u16, z_u16], axis=0)
            add_nvfp4_or_bf16(writer, qkvz_u16, f"{dp}.gdn.qkvz", use_nvfp4_dense, device)

            # Pre-interleave BA: groups of `vpg=2` beta rows followed by `vpg=2` alpha rows
            b_u16 = st.as_bf16_u16(f"{lp}.linear_attn.in_proj_b.weight")  # [nv, H]
            a_u16 = st.as_bf16_u16(f"{lp}.linear_attn.in_proj_a.weight")  # [nv, H]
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
        else:
            # FullAttn layer: fuse [q_proj(8192); k_proj(512); v_proj(512)] -> [9216, 2048]
            q_u16 = st.as_bf16_u16(f"{lp}.self_attn.q_proj.weight")
            k_u16 = st.as_bf16_u16(f"{lp}.self_attn.k_proj.weight")
            v_u16 = st.as_bf16_u16(f"{lp}.self_attn.v_proj.weight")
            qkv_u16 = np.concatenate([q_u16, k_u16, v_u16], axis=0)
            add_nvfp4_or_bf16(writer, qkv_u16, f"{dp}.attn.qkv", use_nvfp4_dense, device)
            add_bf16_direct(writer, st, f"{lp}.self_attn.q_norm.weight", f"{dp}.attn.q_norm")
            add_bf16_direct(writer, st, f"{lp}.self_attn.k_norm.weight", f"{dp}.attn.k_norm")
            o_u16 = st.as_bf16_u16(f"{lp}.self_attn.o_proj.weight")
            add_nvfp4_or_bf16(writer, o_u16, f"{dp}.attn.o", use_nvfp4_dense, device)

        # MoE router + shared expert
        add_bf16_direct(writer, st, f"{lp}.mlp.gate.weight", f"{dp}.moe.router")
        add_bf16_direct(writer, st, f"{lp}.mlp.shared_expert_gate.weight", f"{dp}.moe.sh_gate_w",
                        reshape=(hidden,))
        add_nvfp4_or_bf16(writer, st.as_bf16_u16(f"{lp}.mlp.shared_expert.gate_proj.weight"),
                          f"{dp}.moe.sh_gate", True, device)
        add_nvfp4_or_bf16(writer, st.as_bf16_u16(f"{lp}.mlp.shared_expert.up_proj.weight"),
                          f"{dp}.moe.sh_up", True, device)
        add_nvfp4_or_bf16(writer, st.as_bf16_u16(f"{lp}.mlp.shared_expert.down_proj.weight"),
                          f"{dp}.moe.sh_down", True, device)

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
        # Fold weight_norm: w = original0 * (original1 / ||original1||_2)
        orig0 = st.as_f32("tts.head_code.0.parametrizations.weight.original0")  # [6562, 1]
        orig1 = st.as_f32("tts.head_code.0.parametrizations.weight.original1")  # [6562, 768]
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
        "version": "1.0.0",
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
    ap.add_argument("--model-dir", required=True, help="Path to openbmb/MiniCPM-o-5_5 HF snapshot")
    ap.add_argument("--out-dir", required=True, help="Output .sparkle directory")
    ap.add_argument("--name", default="minicpmo-5.5-nvfp4", help="Pack name in sparkle.json")
    ap.add_argument("--dspark-dir", default="", help="Optional openbmb/MiniCPM-o-5_5-VL-only-DSpark dir")
    ap.add_argument("--token2wav-dir", default="", help="Optional token2wav_causal_vocoder dir")
    ap.add_argument("--dense-dtype", choices=["nvfp4", "bf16"], default="nvfp4")
    ap.add_argument("--bf16-lm-head", action="store_true", help="Keep lm_head in BF16 instead of FP8")
    ap.add_argument("--max-ctx", type=int, default=262144)
    ap.add_argument("--bg-max-ctx", type=int, default=32768)
    ap.add_argument("--aux-max-ctx", type=int, default=16384)
    ap.add_argument("--prefill-chunk", type=int, default=16384)
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--no-tts", action="store_true")
    ap.add_argument("--no-token2wav", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    pack_minicpmo(ap.parse_args())


if __name__ == "__main__":
    main()

<!-- SPDX-License-Identifier: Apache-2.0 -->
# SparkOmni Benchmark & Verification Receipts

All numbers measured natively on 1× NVIDIA DGX Spark (GB10 / SM121, 128 GB UMA,
48 SMs, 273 GB/s theoretical / ~238 GB/s sustained DRAM, CUDA 13.0) using
`minicpmo_bench` and `sparkomni-server` against `openbmb/MiniCPM-o-5_5`
(`35B-A3B` MoE, `NVFP4` packed `.glit` + official `DSpark-15`).

## 2026-12-31 Update — Exact Dense FP8 Default + Opt-In Experimental Sparse-4K

### Full 1K → 262,144 (`256K`) Context Curve (`chunk=16384`)

**Default mode is exact Dense FP8** for both prefill and CUDA-graphed decode (`attention_mode=dense_fp8`),
preserving full-context attention across all 262,144 tokens. The experimental 64-token bounding-box
Sparse-4K acceleration mode (`GLITTER_MINICPMO_EXPERIMENTAL_SPARSE=1`) is opt-in only because paired
long-context quality benchmarks (`8K–256K`) showed material retrieval and perplexity loss under its
fixed 4,096-token distant budget.

| Context Length | Default Dense FP8 Prefill | Default Dense FP8 Decode (`K=1`) | Experimental Sparse-4K Prefill | Experimental Sparse-4K Decode | BF16 Baseline Decode |
|---:|---:|---:|---:|---:|---:|
| 1,024 *(cold)* | 131.0 ms (**7,814 tok/s**) | **123.10 tok/s** *(8.12 ms/tok)* | 123.0 ms (8,325 tok/s) | 122.40 tok/s | 114.5 tok/s |
| 4,096 | 328.5 ms (**12,468 tok/s**) | **120.74 tok/s** *(8.28 ms/tok)* | 334.2 ms (12,255 tok/s) | 117.11 tok/s | 109.2 tok/s |
| 8,192 | 636.0 ms (**12,881 tok/s**) | **117.76 tok/s** *(8.49 ms/tok)* | 624.4 ms (13,121 tok/s) | 116.65 tok/s | 103.4 tok/s |
| 16,384 | 1,332.3 ms (**12,298 tok/s**) | **110.75 tok/s** *(9.03 ms/tok)* | 1,209.7 ms (13,544 tok/s) | 116.02 tok/s | 95.8 tok/s |
| 32,768 | 3,185.9 ms (**10,285 tok/s**) | **102.98 tok/s** *(9.71 ms/tok)* | 2,431.2 ms (13,478 tok/s) | 113.85 tok/s | 84.8 tok/s |
| 65,536 | 8,747.7 ms (**7,492 tok/s**) | **89.01 tok/s** *(11.24 ms/tok)* | 4,884.2 ms (13,418 tok/s) | 113.93 tok/s | 67.2 tok/s |
| 131,072 | 27,316.8 ms (**4,798 tok/s**) | **71.73 tok/s** *(13.94 ms/tok)* | 9,888.9 ms (13,255 tok/s) | 112.57 tok/s | 48.0 tok/s |
| 262,080 (`256K`) | 94,073.8 ms (**2,786 tok/s**) | **50.39 tok/s** *(19.85 ms/tok)* | 20,130.8 ms (13,019 tok/s) | 109.37 tok/s | 31.5 tok/s |
| Warm Hit @262K (+16 tok) | 201.4 ms | **51.64 tok/s** (**1.64× vs BF16**) | 188.8 ms | 110.68 tok/s | 31.5 tok/s |

### Why Sparse-4K Was Moved to Opt-In Experimental Mode

Single-needle NIAH passed 6/6 (`16K → 245,049` tokens) under Sparse-4K, but paired multi-key
retrieval, three-hop reasoning, cross-file formula reconstruction, and fixed-continuation
perplexity tests across `8K–256K` demonstrated unacceptable accuracy loss when distant attention
was truncated to a 4K-token bounding-box budget (e.g., direct decode-only replay dropped from
`62/84` under Dense FP8 to `29/84` under Sparse-4K, and `64K` replay dropped from `15/21` to `0/21`).
Exact Dense FP8 is now the default until a lossless/high-recall long-context acceleration kernel
is verified against the same paired quality suite.

### Short-Context Decode & DSpark-15 Speculative Decoding (`gen=128`, CUDA-Graphed)

Optimizations shipped in Wave 5.1–5.2: dedicated `K=1` fused W4A16 MoE GEMV + shared expert
(direct DSpark tap store, zero intermediate DRAM round-trip), single-launch 128-CTA fused
router GEMV + softmax + top-8, high-MLP `K=1` coalesced W4A16 `gdn_o/attn_o`, Q2 group-64
exact-refined LM head (`0.98 ms -> 0.71 ms`, `224 GB/s`), and concave MoE verify-width
scheduler for DSpark-15 (`Hot-49K` FP8 LM head + L2 FP8 Markov + Dual-SAM Copy Drafter):

| Mode / Workload | Throughput | Notes |
|---|---:|---|
| Serial `K=1` CUDA-Graphed (`L=35..1024`) | **120.1 – 123.1 tok/s** | ~85% of GB10 238 GB/s sustained memory roofline |
| DSpark-15 Speculative — Prose | **137.6 – 140.9 tok/s** | `avg_accept=2.02`, `avg_k=3.40` |
| DSpark-15 Speculative — Fibonacci / Python | **142.0 – 146.6 tok/s** | `avg_accept=2.42–2.51`, `avg_k=4.98–5.06` |
| DSpark-15 Speculative — C++20 Ring Buffer | **129.8 – 133.5 tok/s** | `avg_accept=1.95–1.97`, `avg_k=3.68–3.89` |
| DSpark-15 Speculative — Structured JSON | **120.1 – 128.6 tok/s** | `avg_accept=2.17–2.67`, `copy=4–5` |

### Omnimodal & Full-Duplex 1 Hz TDM Latencies (Warm, Single GB10)

| Module | Latency | Output |
|---|---:|---|
| Whisper-Medium 24L Audio Encoder (1.0 s 16 kHz PCM) | **6.84 ms** | 10 audio tokens |
| MiniCPMV4_7 27L Vision + WindowMerger + Resampler (448×448) | **46.04 ms** | 64 visual tokens (8×8, 3D Canvas M-RoPE) |
| MiniCPMTTS 20L Llama-768 Acoustic LM (CUDA-Graphed) | **47.83 ms** | 25 acoustic codes (1.0 s speech @ 25 Hz) |
| Token2Wav Causal Vocoder (`sparkomni-token2wav`, 24 kHz PCM) | **173.1 ms** / 4.0 s speech | **23.1× real time** (`192,044 B` 24 kHz mono WAV) |
| End-to-End 1.0 s Full-Duplex TDM Tick (Video + Audio + Speak + TTS) | **~190–265 ms** | < 0.27× real-time budget per 1,000 ms tick |
| Lock-Free Barge-In (`/v1/duplex/barge_in`) | **< 1 ms** | Atomic interrupt + official `close_broken_unit()` |

### Continuous-Batched Concurrency Receipts (`sparkomni-server`, 2026-12-30)

True coalesced `M=B` NVFP4/MoE/GDN decode across independent KV banks (`8` default slots = `262K + 7×32K = 491K` KV tokens in `~39 GiB`, `16` configurable slots = `262K + 15×32K = 753K` KV tokens in `~47.5 GiB`):

| Mode / Concurrency | Tokens | Wall Time | Aggregate Throughput | Per-User Speed | Notes |
|---|---:|---:|---:|---:|---|
| Native `B = 1` *(serial)* | 200 | 1.73 s | **115.7 tok/s** | 115.7 tok/s | Bank 1 (keeps 262K Bank 0 free) |
| Native `B = 2` | 400 | 2.43 s | **164.6 tok/s** | 82.3 tok/s | Banks `[2, 3]` |
| Native `B = 4` | 800 | 3.58 s | **223.2 tok/s** | 55.8 tok/s | Banks `[4, 5, 6, 7]` |
| Native `B = 8` *(default max)* | 1,600 | 5.35 s | **299.2 tok/s** | 37.4 tok/s | `2.59×` vs serial (`932/948` char prefix parity vs `B=1`) |
| Native `B = 16` *(`--max-concurrent 16`)* | 3,200 | 8.25 s | **388.0 tok/s** | 24.3 tok/s | `3.35×` vs serial, all 16 banks active |
| Burst `B = 12` over 8 slots | 768 | 3.06 s | **251.3 tok/s** | 20.9 tok/s | 12/12 queued and completed cleanly |

Hardening & isolation verified live on GB10:
- **Gateway Bearer Auth:** unauthenticated `/v1/models` returns `401`; valid Bearer token forwards across `/v1/models`, `/v1/chat/completions` (SSE + JSON), `/v1/duplex/step`, `/v1/audio/speak`.
- **Bank-0 Duplex Pin Guard:** while `/v1/duplex/prepare` is active on Bank 0, explicit `kv_bank: 0` chat returns `409 Conflict` while auto-routed chats cleanly execute on Banks `1..7`.
- **Graceful Shutdown Under Load:** `SIGTERM` during an active 500-token SSE stream drains workers cleanly and exits with `rc=0`.

### Build & Test Parity

- **Public Out-of-Tree Build (`Enntity/glitter v0.4.2`, commit `20130f11`):** `install/build.sh --native` compiles `libglitter_sparkle_minicpmo.so` + `sparkomni-server` with 0 warnings.
- **GB10 SM121 (`nvcc` + C++20):** 0 warnings, `ALL MINICPMO TESTS PASSED`, `smoke.py` (`ALL SPARKOMNI SMOKE TESTS PASSED`), live HD vision (`highway.png`), live audio (`user_audio.wav`), live 8 s full-duplex video+audio+24 kHz voice (`omni_duplex1.mp4`).
- **macOS Host-Only CPU Build:** 0 warnings, `ALL MINICPMO TESTS PASSED`.

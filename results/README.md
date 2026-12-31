<!-- SPDX-License-Identifier: Apache-2.0 -->
# SparkOmni Benchmark & Verification Receipts

All numbers measured natively on 1× NVIDIA DGX Spark (GB10 / SM121, 128 GB UMA,
48 SMs, 273 GB/s theoretical / ~238 GB/s sustained DRAM, CUDA 13.0) using
`minicpmo_bench` and `sparkomni-server` against `openbmb/MiniCPM-o-5_5`
(`35B-A3B` MoE, `NVFP4` packed `.glit` + official `DSpark-15`).

## 2026-12-31 (`v0.3.0`) — Stratified Multipole Q2 FlashAttention-2 (`SMQ2-8`) Default

SparkOmni `v0.3.0` retires the legacy lossy 64-token bounding-box Sparse-4K mode and
makes **Stratified Multipole Q2 FlashAttention-2 (`SMQ2-8`, `attention_mode=smq2_fp8`)**
the default across all 262,144 tokens, alongside fixing 3 shared-memory WAR hazards in
`kernels_moe.cu` so repeated Dense FP8 runs are bit-identical (`KL = 0.000000`).

**How `SMQ2-8` preserves Dense-grade accuracy at 3.05× prefill and 1.70× decode speedup:**
- Exact Dense FP8 attention below `<= 16,384` tokens (prefill) and `<= 8,192` tokens (decode).
- Persistent warp-coalesced per-token 2-bit key index (`Q2_g32`, `72 B/tok`, 32-token blocked
  layout `[nkv, n_blk32, 8, 32]`) scored in decode at 1 thread/token via `__dp4a` (`100.0%`
  top-3 peak recall across all 160 heads at 64K).
- Persistent 4-token FP8 key summaries (`K_mean4`) scored on Tensor Cores for prefill
  selection (`max(K_mean4_lo, K_mean4_hi)` per 8-token block).
- Deterministic 256-bin histogram Top-K + deterministic uniform stratified Horvitz-Thompson
  background sampling over 8-token blocks (`16` sink + `64` local + `816` exact peak + `128`
  stratified MC = `1,024` blocks = `8,192` exact FP8 K+V tokens per head; mean per-layer
  64K attention `RelL2 = 0.0247`, `~0.9997` cosine similarity).
- Exact Dense FP8 across all 262K tokens remains one env var away (`GLITTER_MINICPMO_FORCE_DENSE=1`).

### Full 1K → 262,144 (`256K`) Context Curve (`chunk=16384`, 32-tok `K=1` Decode)

Command: `./minicpmo_bench --pack ~/models/minicpmo-5.5-nvfp4.sparkle --mode ctx256k --max-ctx 262144 --chunk 16384`
Startup telemetry: `Loaded in 4779.4 ms (weights 21.47 GiB, KV 16.08 GiB across 8 banks, scratch 2339.1 MiB, Attn=SMQ2-FP8, DSpark=ON, Audio=ON, Vision=ON, TTS=ON)`.

| Context Length | Default `SMQ2-8` Prefill | Default `SMQ2-8` Decode (`K=1`) | Exact Dense FP8 Prefill | Exact Dense FP8 Decode (`K=1`) | BF16 Baseline Decode |
|---:|---:|---:|---:|---:|---:|
| 1,024 *(cold)* | 124.8 ms (**8,205 tok/s**) | **121.72 tok/s** *(8.22 ms/tok)* | 131.0 ms (7,814 tok/s) | 123.10 tok/s *(8.12 ms/tok)* | 114.5 tok/s |
| 4,096 | 331.2 ms (**12,369 tok/s**) | **119.07 tok/s** *(8.40 ms/tok)* | 328.5 ms (12,468 tok/s) | 120.74 tok/s *(8.28 ms/tok)* | 109.2 tok/s |
| 8,192 | 635.6 ms (**12,888 tok/s**) | **113.65 tok/s** *(8.80 ms/tok)* | 636.0 ms (12,881 tok/s) | 117.76 tok/s *(8.49 ms/tok)* | 103.4 tok/s |
| 16,384 | 1,342.0 ms (**12,209 tok/s**) | **110.30 tok/s** *(9.07 ms/tok)* | 1,332.3 ms (12,298 tok/s) | 110.75 tok/s *(9.03 ms/tok)* | 95.8 tok/s |
| 32,768 | 2,812.7 ms (**11,650 tok/s**) | **108.60 tok/s** *(9.21 ms/tok)* | 3,185.9 ms (10,285 tok/s) | 102.98 tok/s *(9.71 ms/tok)* | 84.8 tok/s |
| 65,536 | 5,913.7 ms (**11,082 tok/s**, **1.48×**) | **105.17 tok/s** *(9.51 ms/tok, **1.18×**)* | 8,747.7 ms (7,492 tok/s) | 89.01 tok/s *(11.24 ms/tok)* | 67.2 tok/s |
| 131,072 | 13,037.1 ms (**10,054 tok/s**, **2.10×**) | **96.91 tok/s** *(10.32 ms/tok, **1.35×**)* | 27,316.8 ms (4,798 tok/s) | 71.73 tok/s *(13.94 ms/tok)* | 48.0 tok/s |
| **262,080 (`256K`)** | 30,833.9 ms (**8,500 tok/s**, **3.05×**) | **84.75 tok/s** *(11.80 ms/tok, **1.68×**)* | 94,073.8 ms (2,786 tok/s) | 50.39 tok/s *(19.85 ms/tok)* | 31.5 tok/s |
| Warm Hit @262K (+16 tok) | 193.2 ms | **87.92 tok/s** (**1.70× Dense · 2.79× BF16**) | 201.4 ms | 51.64 tok/s *(1.64× BF16)* | 31.5 tok/s |

### Paired Long-Context Accuracy & Determinism Audit (`8K–256K`)

Evaluated across `8K, 16K, 32K, 64K, 128K, 256K` comparing exact Dense FP8 (`DD`, repeated as
`DD2`), `SMQ2-8` decode on Dense prefill (`DS`), `SMQ2-8` prefill with Dense decode (`SD`),
and full default `SMQ2-8` (`SS`) against the retired `v0.2.0` Sparse-4K mode:

| Metric | Dense (`DD`) | Repeat (`DD2`) | `SMQ2-8` (`DS`) | `SMQ2-8` (`SD`) | `SMQ2-8` (`SS`, Default) | Retired Sparse-4K |
|---|---:|---:|---:|---:|---:|---:|
| Direct Decode Replay (`8K–64K`, 84 items) | `57 / 84` | `57 / 84` | **`57 / 84`** (`84/84` identical) | — | — | `14 / 84` (`0/21` @ 64K) |
| Short Tasks (`8K–256K`, 42 items) | `28 / 42` | `28 / 42` | **`28 / 42`** | **`29 / 42`** | **`29 / 42`** (`5/7` @ 256K) | `8 / 42` |
| Summary Facts (`8K–256K`, 36 items) | `36 / 36` | `36 / 36` | **`36 / 36`** | **`36 / 36`** | **`36 / 36`** | `14 / 36` |
| Long-Form Keys (`8K–256K`, 54 items) | `0 / 54` | `0 / 54` | **`17 / 54`** | **`9 / 54`** | **`9 / 54`** | `0 / 54` |
| Mean KL (`code+prose`, `8K–256K`) | `0.00000` | **`0.00000`** | **`0.01859`** (`0.00183` @ 256K) | `0.03651` | **`0.04265`** (`0.01088` @ 256K) | `0.381` nats |
| Geo-Mean PPL Ratio (`code+prose`, `8K–256K`) | `1.0000` | **`1.0000`** | **`0.9861`** (`-1.4%`) | `0.9822` | **`0.9753`** (`-2.5%`) | `1.515` (`+51.5%`) |
| Top-1 Agreement (`code+prose`, `8K–256K`) | `100.00%` | **`100.00%`** | **`96.93%`** (`97.9%` @ 256K) | `95.01%` | **`94.39%`** (`96.8%` @ 256K) | `78.5%` |
| Continuation `answer` KL / PPL (`8K–256K`) | `0.0000 / 1.000` | `0.0000 / 1.000` | **`0.00180 / 1.0084`** | — | **`0.02968 / 0.9920`** | — |

### 6 / 6 Single-Needle NIAH Verification (`SMQ2-8` Default, `16K → 245,049` Tokens)

| Case | Prompt Tokens | Prefill Speed | Result |
|---|---:|---:|---:|
| 16K @ 50% depth | 16,522 | `11,795 tok/s` | **PASS** |
| 32K @ 50% depth | 32,960 | `11,443 tok/s` | **PASS** |
| 64K @ 35% depth | 65,674 | `10,810 tok/s` | **PASS** |
| 131K @ 65% depth | 131,208 | `9,878 tok/s` | **PASS** |
| 245K @ 10% depth | 245,049 | `8,619 tok/s` | **PASS** |
| 245K @ 50% depth | 245,049 | `8,644 tok/s` | **PASS** |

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

### Continuous-Batched Concurrency Receipts (`sparkomni-server`)

True coalesced `M=B` NVFP4/MoE/GDN decode across independent KV banks (`8` default slots = `262K + 7×32K = 491K` KV tokens in `~40.5 GiB`, `16` configurable slots = `262K + 15×32K = 753K` KV tokens in `~49.5 GiB`):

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

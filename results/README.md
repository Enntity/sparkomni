<!-- SPDX-License-Identifier: Apache-2.0 -->
# SparkOmni Benchmark & Verification Receipts

All numbers measured natively on 1× NVIDIA DGX Spark (GB10 / SM121, 128 GB UMA,
48 SMs, CUDA 13.0) using `minicpmo_bench` against `openbmb/MiniCPM-o-5_5`
(`NVFP4` packed `.glit` + official `DSpark-15`).

## 2026-12-30 Checkpoint (`94b50e9`) — Flat 12K–13.6K Prefill Across 256K Context

### Prefill Throughput (`chunk=16384`, persistent incremental FP8 KV + bounding-box sparse FA2)

| Prompt Length | Latency | Throughput | Mode |
|---:|---:|---:|---|
| 1,024 *(cold)* | 124.4 ms *(118.7 ms @8K chunk)* | 8,233.8 tok/s *(8,623.8 @8K)* | Exact dense |
| 4,096 | 335.2 ms | **12,219.5 tok/s** | Exact dense |
| 8,192 | 624.3 ms | **13,121.5 tok/s** | Sparse-4K FP8 |
| 16,384 | 1,204.6 ms | **13,601.3 tok/s** | Sparse-4K FP8 |
| 32,768 | 2,436.9 ms | **13,446.7 tok/s** | Sparse-4K FP8 |
| 65,536 | 4,905.9 ms | **13,358.6 tok/s** | Sparse-4K FP8 |
| 131,072 | 9,898.6 ms | **13,241.4 tok/s** | Sparse-4K FP8 |
| 262,080 (`256K`) | 20,278.3 ms | **12,924.1 tok/s** | Sparse-4K FP8 |
| Warm Hit @262K (+16 tok) | 187.43 ms | — | Prefix checkpoint hit |

### Needle-in-a-Haystack Long-Context Accuracy (`chunk=16384`, 6 / 6 PASSED)

| Prompt Tokens | Depth | Prefill Speed | Expected / Got | Status |
|---:|---:|---:|---|---|
| 16,433 | 20% | 13,149.3 tok/s | `COBALT-4829-FALCON` | PASS |
| 32,833 | 50% | 13,287.5 tok/s | `AMBER-9173-QUARTZ` | PASS |
| 65,593 | 35% | 13,268.0 tok/s | `ZIRCON-6042-ORBIT` | PASS |
| 131,114 | 15% | 13,199.4 tok/s | `VELVET-3581-PRISM` | PASS |
| 245,049 | 10% | 13,085.2 tok/s | `SAPPHIRE-7714-NOVA` | PASS |
| 245,049 | 50% | 13,039.9 tok/s | `EMERALD-2906-LYRA` | PASS |

### Decode & Omnimodal Modules (Baseline Pre-Decode-Crush)

- **Serial K=1 CUDA-Graphed Decode:** `114.5 tok/s` @1K, `84.8 tok/s` @32K, `67.2 tok/s` @64K, `48.0 tok/s` @128K, `31.5 tok/s` @262K (100% lossless BF16 KV).
- **DSpark-15 + Dual-SAM Copy Drafter:** Prose `147.3 tok/s`, Fib `146.4 tok/s`, Code `117.5 tok/s`, JSON `118.0 tok/s`.
- **Whisper-Medium 24L Audio Encoder (1.0 s PCM, warm):** `7.23 ms -> 10 tokens`.
- **MiniCPMV4_7 27L Vision + WindowMerger + Resampler (448×448, warm):** `46.91 ms -> 64 tokens`.
- **MiniCPMTTS 20L Llama-768 CUDA-Graphed (25 codes = 1.0 s audio, warm):** `48.13 ms`.

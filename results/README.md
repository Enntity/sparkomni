<!-- SPDX-License-Identifier: Apache-2.0 -->
# SparkOmni Benchmark & Verification Receipts

All numbers measured natively on 1× NVIDIA DGX Spark (GB10 / SM121, 128 GB UMA,
48 SMs, 273 GB/s theoretical / ~238 GB/s sustained DRAM, CUDA 13.0) using
`minicpmo_bench` and `sparkomni-server` against `openbmb/MiniCPM-o-5_5`
(`35B-A3B` MoE, `NVFP4` packed `.glit` + official `DSpark-15`).

## 2027-01-01 (`v0.4.4`) — Default `Quest-Hybrid-FP8` Long-Context Prefill (`2.04×` Faster at `262K`, `+0.0121 / +0.0092` Honest BF16 NLL, `15/15` Gates, `32/32` BF16 Answers)

Measured on a clean out-of-tree native build of `sparkomni-server v0.4.4` (`eb0fdaf15d46205055e0f49e1d9c56016b050317`) against pinned public `Enntity/glitter` (`20130f11b643034ba276782b011e0fb5aa7759ac`) and published HuggingFace pack `Enntity/MiniCPM-o-5_5-NVFP4-Sparkle` (`b3c87b755764201af0e14510ec8c7854f6a66a8a`, `minicpmo-5.5.glit` `22.82 GiB` / `2,441` tensors, zero environment overrides) on one idle NVIDIA DGX Spark (`GB10`, driver `580.196.07`, `sparkgov 0.1.3 balanced`, dynamic clocks):

`Loaded in 6621.8 ms (weights 22.82 GiB, KV 15.39 GiB across 8 banks, scratch 2407.1 MiB, Prefill=MXFP8, Attn=Quest-Hybrid-FP8, DSpark=ON, Audio=ON, Vision=ON, TTS=ON)`

### Key Changes Verified in `v0.4.4`

1. **`Quest-Hybrid-FP8` default long-context prefill (`<=16K` 100% Exact Dense FP8; `>16K` L4/L5 Dense FP8 + Quest NVFP4 on the other 8 layers):**
   Eliminates the quadratic prefill cliff past `32K` without degrading short-context accuracy or decode precision. Prompts up to `16K` execute 100% Exact Dense FP8 FA-2 across all 10 full-attention layers. Past `16K`, retrieval-head layers `L4` and `L5` (transformer layers 19 and 23, default bitmask `0x030`) stay Exact Dense FP8 while the other 8 full-attention layers run per-8-token Quest NVFP4 bounding-box selection (`K_mid + 0.5 * K_rad`, `1,024` blocks = `8,192` exact tokens, `q_pool=1`, `MC_BLKS=0`) + fused MXFP8 W16 FlashAttention-2, followed by an exact `512`-token Exact Dense FP8 tail. Decode and DSpark-15 verify stay 100% Exact Dense FP8.
2. **Honest `prompt_logprobs` & lean KV slab (`+0.34 GiB` across 8 banks):**
   Removed the `return_prompt_logprobs` dense-override bypass so prompt scoring runs the identical attention path as generation. Skipped allocating the unused `Q2` decode index and sized Quest bounding-box descriptors to their exact `144 B` per 8-token block (`15.39 GiB` KV across 8 banks vs `15.05 GiB` in `v0.4.3`). `GLITTER_MINICPMO_FORCE_DENSE=1` restores all-layer Dense FP8.

### Protocol 6 SparkModelBench Summary (`minicpm-o-55-sparkomni-044-tp1`, suite `dd1ea53be220`, `effort=low`, `n=1` session)

#### 1. Exact-Depth Prefill & Warm Replay (`8K–131K` Protocol 6 + `262K` 3-pair supplement on same server)

| Depth (tokens) | `v0.4.3` Dense FP8 | **`v0.4.4` Quest-Hybrid-FP8** | Speedup | `v0.4.4` Cold Wall | Warm Cached | `v0.4.4` Warm Replay |
|---:|---:|---:|---:|---:|---:|---:|
| `8,192` | `16,980.6 tok/s` | **`16,963.5 tok/s`** | `1.00×` | `0.483 s` | `8,191` | **`12.0 ms`** (`685K tok/s`) |
| `32,768` | `14,475.5 tok/s` | **`15,437.9 tok/s`** | **`1.07×`** | `2.123 s` | `32,767` | **`14.9 ms`** (`2.20M tok/s`) |
| `65,536` | `11,206.1 tok/s` | **`14,221.4 tok/s`** | **`1.27×`** | `4.608 s` | `65,535` | **`19.4 ms`** (`3.38M tok/s`) |
| `131,072` | `7,821.5 tok/s` | **`12,196.7 tok/s`** | **`1.56×`** | `10.746 s` | `131,071` | **`30.1 ms`** (`4.35M tok/s`) |
| `262,080` *(3-pair supp.)* | `4,838.7 tok/s` (`54.16 s`) | **`9,871.1 tok/s`** | **`2.04×`** | **`26.550 s`** | `262,079` | **`60.2 ms`** (`4.35M tok/s`) |

#### 2. Real-World Decode (`decode5`, DSpark-15, Exact Dense FP8 Decode, `15/15` Gates)

| Lane (5 runs each) | `v0.4.3` Median | **`v0.4.4` Median** | Median Time-to-Last | Output Tokens (5 runs) | Gates |
|---|---:|---:|---:|---|---:|
| `code` | `234.08 tok/s` | **`228.43 tok/s`** | `6.76 s` | `[1264, 1655, 1588, 1374, 2658]` | **5 / 5** |
| `prose` | `260.93 tok/s` | **`250.88 tok/s`** | `17.13 s` | `[3957, 2620, 4335, 4187, 4529]` | **5 / 5** |
| `structured` | `340.06 tok/s` | **`339.07 tok/s`** | `5.46 s` | `[1192, 2093, 1010, 1886, 1749]` | **5 / 5** |

#### 3. Fidelity, Needles, C4, Concurrency, Quality, Capabilities & Answer Parity (`v0.4.4`)

- **Honest Teacher-Forced Prompt NLL (`echo`, `skip_tokens=32`, `55,671` tokens, identical Quest-Hybrid-FP8 prefill):** `0` non-finite in `16.00 s`: `short` **`1.68678`** (PPL `5.40`, **`+0.0121`** vs official 3-start BF16 ref `1.6747`), `long_32k` **`0.82768`** (PPL `2.29`, **`+0.0092`** vs official 3-start BF16 ref `0.8185`, lower NLL than `v0.4.3`'s `0.82852`), overall **`1.20121`** (PPL `3.32`).
- **Protocol 6 Shared Answer Bank (`answers-v3`):** **`32/32`** exact matches to the official 3-start BF16 reference (`16/16` serial + `16/16` 4-client overlap; `8/8 + 8/8` visible pairs, `0` errors).
- **Two-Hop Needles (`16K–128K`, `effort=low`):** **`18 / 24` (`75.00%`)** in `143.45 s` (`16K`: `6/6` in `12.91 s`; `32K`: `6/6` in `16.71 s`; `64K`: `4/6` in `29.25 s`; `128K`: `2/6` in `84.58 s`). Compared to `v0.4.3` all-layer Dense FP8 (`20/24`), this trades 2 needles past `64K` for a `2.04×` speedup at `262K`; `GLITTER_MINICPMO_FORCE_DENSE=1` restores `20/24`.
- **RigMark Quality (`12` agentic tasks):** **`8 / 12` passed**, **`12 / 12` finished cleanly** in `183.5 s` (`python-expiry`, `go-worker-pool`, `go-transfer-ledger`, `stock-transfer`, `payment-recovery`, `ticket-routing`, `evidence-revisions`, `long-context-retrieval`).
- **Staggered C4 (`4 × ~18K`, 400 tokens, `ignore_eos=true`):** `3/3` measured rounds complete, median wall **`13.40 s`**, max visible gap **`0.33 s`**.
- **RigMark Concurrency (`256` tokens, median of 3 rounds):** `c1` `188.58` (`199.11` stream), `c2` `170.45` (`89.87`), `c4` `238.87` (`62.83`), `c8` **`316.16 tok/s`** aggregate (`43.05` stream, `0.43 s` TTFT).
- **Capabilities (`MiniCPM-o-5.5` inline probes):** **`6 / 6` passed** (`text`, `chat`, `tools`, `reasoning`, `context` at `262,143` tokens, `vision`); `audio` and `video` require external evidence.
- **Smoke Check:** `install/smoke.py` (`ALL SPARKOMNI SMOKE TESTS PASSED`, `B=4` `215.3 tok/s`, Bank-0 duplex pin `409`, duplex step & lock-free barge-in).

## 2027-01-01 (`v0.4.3`) — `15/15` Protocol 6 Decode Gates (`234–340 tok/s`), `8/12` Quality, Bit-Exact BF16 NLL (`+0.012 / +0.010`), and `20/24` 2-Hop Needles

Measured on a clean out-of-tree native build of `sparkomni-server v0.4.3` (`cacf30202e0491443114d9ebb54fb2229f566940`) against pinned public `Enntity/glitter` (`20130f11b643034ba276782b011e0fb5aa7759ac`) and published HuggingFace pack `Enntity/MiniCPM-o-5_5-NVFP4-Sparkle` (`b3c87b755764201af0e14510ec8c7854f6a66a8a`, `minicpmo-5.5.glit` `22.82 GiB` / `2,441` tensors, 20/20 SHA-256 checks passed, 0 compiler warnings, zero environment overrides) on one idle NVIDIA DGX Spark (`GB10`, driver `580.196.07`, `sparkgov 0.1.3 balanced`, dynamic clocks):

`Loaded in 7.605 s (weights 22.82 GiB, KV 15.05 GiB across 8 banks, scratch 2403.1 MiB, Prefill=MXFP8, Attn=Dense-FP8, DSpark=ON, Audio=ON, Vision=ON, TTS=ON)`

### Key Changes Verified in `v0.4.3`

1. **Raised `reasoning_effort` thinking safety budgets + `chat_template_kwargs.reasoning_effort` support:**
   `v0.4.2` capped `reasoning_effort=low` at `1,024` thinking tokens, which cut off MiniCPM-o 5.5's natural reasoning on long prose (`~1,600–3,600` tokens) and structured JSON (`~750–1,600` tokens), causing two missed Protocol 6 decode gates (`prose` #2 empty visible reply, `structured` #4 truncated mid-JSON). `v0.4.3` raises the safety caps to `4,096` for `low` (capped at `3/4` of `max_tokens` when `max_tokens >= 1024`), `8,192` for `medium`, `16,384` for `high`, and unlimited for `xhigh` (`none`/`minimal`/`off` disable thinking; explicit `thinking_token_budget` still overrides).
2. **Post-forced-`</think>` non-empty visible-token guard:**
   When a runaway greedy thinking loop hits `thinking_token_budget` and `</think>` is force-injected, `MiniCpmoEngine` now suppresses stop tokens (`<|im_end|>`, `<|endoftext|>`) until at least one non-whitespace visible token is emitted. On the Protocol 6 run this recovered a looping `code` sample (`5,319` total tokens -> valid Go package + tests) and lifted decode gates from `13/15` (`v0.4.2`) to **`15/15`**, while lifting RigMark Quality from `7/12` to **`8/12`** (`go-worker-pool` now passes).

### Protocol 6 SparkModelBench Summary (`minicpm-o-55-sparkomni-043-tp1`, `effort=low`, `n=1` session)

#### 1. Real-World Decode (`decode5`, DSpark-15, Default Dense FP8, `15/15` Gates)

| Lane (5 runs each) | `v0.4.2` Median | **`v0.4.3` Median** | Median Time-to-Last | Output Tokens (5 runs) | Gates |
|---|---:|---:|---:|---|---:|
| `code` | `231.22 tok/s` | **`234.08 tok/s`** | `8.68 s` | `[2079, 2755, 1592, 5319, 1627]` | **5 / 5** |
| `prose` | `206.44 tok/s` | **`260.93 tok/s`** | `17.49 s` | `[4871, 4447, 4290, 4321, 4364]` | **5 / 5** |
| `structured` | `307.62 tok/s` | **`340.06 tok/s`** | `3.58 s` | `[1194, 1085, 1114, 1009, 2259]` | **5 / 5** |

#### 2. Exact-Depth Dense FP8 + MXFP8 Prefill & Warm Replay (`8K–131K` Protocol 6 + `262K` supplement, medians of 3 pairs on same server)

| Depth (tokens) | Cold Cached | Cold End-to-End | Cold Wall | Warm Cached | Warm Replay Wall |
|---:|---:|---:|---:|---:|---:|
| `8,192` | `0` | **`16,980.6 tok/s`** | `0.482 s` | `8,191` | **`12.0 ms`** (`687K tok/s`) |
| `32,768` | `0` | **`14,475.5 tok/s`** | `2.264 s` | `32,767` | **`15.2 ms`** (`2.15M tok/s`) |
| `65,536` | `0` | **`11,206.1 tok/s`** | `5.848 s` | `65,535` | **`19.1 ms`** (`3.43M tok/s`) |
| `131,072` | `0` | **`7,821.5 tok/s`** | `16.758 s` | `131,071` | **`26.3 ms`** (`4.98M tok/s`) |
| `262,080` *(3-pair supplement)* | `0` | **`4,838.7 tok/s`** | `54.164 s` | `262,079` | **`60.6 ms`** (`4.33M tok/s`) |

#### 3. Fidelity, Needles, C4, Concurrency, Quality & Capabilities (`v0.4.3`)

- **Teacher-Forced Prompt NLL (`echo`, `skip_tokens=32`, `55,671` tokens):** `0` non-finite in `16.10 s`, bit-exact to `v0.4.2`: `short` **`1.68805`** (PPL `5.41`, **`+0.01212`** vs BF16 ref `1.67592`), `long_32k` **`0.82852`** (PPL `2.29`, **`+0.01004`** vs BF16 ref `0.81848`), overall **`1.20223`** (PPL `3.33`).
- **Protocol 6 Decode Fidelity (`visible-v2`):** **`8/8`** usable serial pairs and **`8/8`** usable four-client pairs with full top-5 token logprobs and bytes (`0` errors).
- **Two-Hop Needles (`16K–128K`, `effort=low`):** **`20 / 24` (`83.33%`)** in `144.39 s` (`16K`: `6/6` in `12.13 s`; `32K`: `6/6` in `18.12 s`; `64K`: `5/6` in `37.90 s`; `128K`: **`3/6`** in `76.24 s`).
- **RigMark Quality (`12` agentic tasks):** **`8 / 12` passed**, **`12 / 12` finished cleanly** in `154.6 s` (`python-expiry`, `go-worker-pool`, `go-transfer-ledger`, `stock-transfer`, `payment-recovery`, `ticket-routing`, `evidence-revisions`, `long-context-retrieval`).
- **Staggered C4 (`4 × ~18K`, 400 tokens, `ignore_eos=true`):** `3/3` measured rounds complete, median wall **`13.15 s`**, max visible gap **`0.33 s`**.
- **RigMark Concurrency (`256` tokens, median of 3 rounds):** `c1` `187.60` (`197.84` stream), `c2` `171.47` (`90.16`), `c4` `238.03` (`62.83`), `c8` **`314.02 tok/s`** aggregate (`42.80` stream, `0.43 s` TTFT). Steady-state `B = 8` (`8 × 200` tokens, `ignore_eos=true`): **`340.3 tok/s`** aggregate (`4.702 s`).
- **Capabilities (`MiniCPM-o-5.5` inline probes):** **`6 / 6` passed** (`text`, `chat`, `tools`, `reasoning`, `context` at `262,143` tokens, `vision`); `audio` and `video` require external evidence.
- **Smoke Check:** `install/smoke.py` (`ALL SPARKOMNI SMOKE TESTS PASSED`, `B=4` `219.7 tok/s`, Bank-0 duplex pin `409`, duplex step & lock-free barge-in).

## 2027-01-01 (`v0.4.2`) — Native SM121 MXFP8 Dense+Shared Prefill, BF16-Verified Fidelity (`+0.012 / +0.010` NLL), `20/24` 2-Hop Needles, and Inline GDN Checkpointing

Measured on a clean out-of-tree native build of `sparkomni-server v0.4.2` (`e5245ffc5a241bfab0915cd5698d716243ff5865`) against pinned public `Enntity/glitter` (`20130f11b643034ba276782b011e0fb5aa7759ac`) and published HuggingFace pack `Enntity/MiniCPM-o-5_5-NVFP4-Sparkle` (`b3c87b755764201af0e14510ec8c7854f6a66a8a`, `minicpmo-5.5.glit` `22.82 GiB` / `2,441` tensors, 20/20 SHA-256 checks passed, 0 compiler warnings, zero environment overrides):

`Loaded in 3791.1 ms (weights 22.82 GiB, KV 15.05 GiB across 8 banks, scratch 2403.1 MiB, Prefill=MXFP8, Attn=Dense-FP8, DSpark=ON, Audio=ON, Vision=ON, TTS=ON)`

### Key Changes Verified in `v0.4.2`

1. **Native SM121 MXFP8 dense+shared prefill (`+0.0121` short / `+0.0100` 32K drift vs BF16, down from `+0.0354` / `+0.0320`):**
   Added native `cuBLASLt` MXFP8 (`E4M3FN`, block-32 `UE8M0` scales, `+1.35 GiB`) for all 40 layers' dense recurrent/attention and shared-expert prefill projections (`n > 32`) paired with NVFP4 decode weights (`n <= 32`) and `inv_g=32` W4A4 routed experts, keeping the stock rowwise FP8 LM head and FP8 router unchanged. Both prompt NLL scoring and ordinary generation execute the exact same MXFP8 prefill path. Eliminated all `n < 64` / `SMQ2` attention-to-MXFP8 format mismatches and hardened TopK/DSpark token bounds.
2. **Inline mid-chunk `near_end` GDN prefix checkpointing (`~0.12 ms` vs `~65–72 ms` tail-split):**
   Saves exact GDN recurrent state and conv1d tail at `near_end` directly inside the GDN prefill kernel without splitting the prefill chunk or launching a second MoE pass, keeping exact warm replay at `11–60 ms` across `8K–262K` and edited-prefix reuse (`32,512/32,768` cached) at `97 ms` vs `2.18 s` cold.
3. **Long-context two-hop retrieval jumped to `20/24` (`83.33%`), with `3/6` at `128K`:**
   On Protocol 6 SparkModelBench (`effort=low`, `n=1` session), MXFP8 dense+shared prefill lifted two-hop needle accuracy from `18/24` (`75.0%`) in `v0.4.1` to `20/24` (`83.33%`) — including `3/6` at `128K` (`144,561` median prompt tokens, up from `1/6`) — while cutting needles wall time from `157.3 s` to `135.8 s`.

### Protocol 6 SparkModelBench Summary (`minicpm-o-55-sparkomni-042-tp1`, `effort=low`, `n=1` session)

#### 1. Real-World Decode (`decode5`, DSpark-15, Default Dense FP8)

| Lane (5 runs each) | `v0.4.1` Median | **`v0.4.2` Median** | Median Time-to-Last | Output Tokens (5 runs) | Gates |
|---|---:|---:|---:|---|---:|
| `code` | `239.35 tok/s` | **`231.22 tok/s`** | `6.61 s` | `[1468, 1783, 1965, 1181, 1434]` | **5 / 5** |
| `prose` | `216.07 tok/s` | **`206.44 tok/s`** | `11.76 s` | `[2560, 1026, 2072, 3637, 1989]` | **4 / 5** |
| `structured` | `356.38 tok/s` | **`307.62 tok/s`** | `4.69 s` | `[1234, 992, 1823, 1368, 1629]` | **4 / 5** |

#### 2. Exact-Depth Dense FP8 + MXFP8 Prefill & Warm Replay (`8K–131K` Protocol 6 medians of 3 pairs; `262K` single-pair supplement on same server)

| Depth (tokens) | Cold Cached | Cold End-to-End | Cold Wall | Warm Cached | Warm Replay Wall |
|---:|---:|---:|---:|---:|---:|
| `8,192` | `0` | **`17,266.6 tok/s`** | `0.474 s` | `8,191` | **`12.0 ms`** (`681K tok/s`) |
| `32,768` | `0` | **`14,965.5 tok/s`** | `2.190 s` | `32,767` | **`15.1 ms`** (`2.18M tok/s`) |
| `65,536` | `0` | **`11,499.8 tok/s`** | `5.699 s` | `65,535` | **`19.4 ms`** (`3.38M tok/s`) |
| `131,072` | `0` | **`7,897.6 tok/s`** | `16.597 s` | `131,071` | **`26.0 ms`** (`5.04M tok/s`) |
| `262,080` *(supplement)* | `0` | **`4,919.0 tok/s`** | `53.279 s` | `262,079` | **`59.8 ms`** |

#### 3. Fidelity, Needles, C4, Concurrency, Quality & Capabilities (`v0.4.2`)

- **Teacher-Forced Prompt NLL (`echo`, `skip_tokens=32`, `55,671` tokens):** `0` non-finite in `15.89 s`.
  - Protocol 6 launch: `short` **`1.68805`** (PPL `5.41`, **`+0.01212`** vs BF16 ref `1.67592`), `long_32k` **`0.82852`** (PPL `2.29`, **`+0.01004`** vs BF16 ref `0.81848`), overall **`1.20223`** (PPL `3.33`).
  - Second fresh launch on `e5245ffc`: `short` **`1.68678`** (`+0.01086`), `long_32k` **`0.82852`** (`+0.01004`, bit-exact), overall `1.20168`. Both launches clear the `+0.015` drift limit on both slices.
- **BF16 Reference Answers (`MiniCPM-o-5.5` 32-case bank, serial + 4-client overlap):** **`32 / 32`** (`1: 8/8`, `1: 8/8`, `4: 8/8 overlap=True`, `4: 8/8 overlap=True`).
- **Protocol 6 Decode Fidelity (`visible-v2`):** **`8/8`** usable serial pairs and **`8/8`** usable four-client pairs with full top-5 token logprobs and bytes.
- **Two-Hop Needles (`16K–128K`, `effort=low`):** **`20 / 24` (`83.33%`)** in `135.77 s` (`16K`: `6/6` in `11.94 s`; `32K`: `6/6` in `17.76 s`; `64K`: `5/6` in `36.68 s`; `128K`: **`3/6`** in `69.39 s`).
- **Staggered C4 (`4 × ~18K`, 400 tokens, `ignore_eos=true`):** `3/3` measured rounds complete, median wall **`12.64 s`**, max visible gap **`0.33 s`**.
- **RigMark Concurrency (`256` tokens, median of 3 rounds):** `c1` `188.55` (`199.01` stream), `c2` `172.87` (`90.45`), `c4` `240.48` (`63.53`), `c8` **`316.83 tok/s`** aggregate (`44.11` stream, `0.43 s` TTFT). Steady-state `B = 8` (`8 × 200` tokens, `ignore_eos=true`): **`332.58 tok/s`** aggregate (`4.811 s`).
- **RigMark Quality (`12` agentic tasks):** `7 / 12` passed, **`12 / 12` finished cleanly** in `152.3 s` (down from `498.3 s` in `v0.4.1`).
- **Capabilities (`MiniCPM-o-5.5` inline probes):** **`6 / 6` passed** (`text`, `chat`, `tools`, `reasoning`, `context` at `262,143` tokens, `vision`); `audio` and `video` require external evidence.
- **Smoke & Opt-In Checks:** `install/smoke.py` (`ALL SPARKOMNI SMOKE TESTS PASSED`, `B=4` `215.9 tok/s`, Bank-0 duplex pin `409`, duplex step & lock-free barge-in), `n = 1..129` cold/warm boundary suite (`0.000000` max logprob delta on warm `+35`-token continuation), and opt-in `GLITTER_MINICPMO_SMQ2_ATTN=1` 32K sanity PASS.

## 2026-12-31 (`v0.4.1`) — Exact Dense FP8 Default, Fixed DSpark-15 (`216–352 tok/s`), and Full OpenAI/Benchmark API Compliance

Measured on standalone out-of-tree `sparkomni-server v0.4.1` built via `install/build.sh --native` against pinned public `Enntity/glitter` with 0 compiler warnings (`Loaded in 4964.8 ms, weights 21.47 GiB, KV 15.05 GiB across 8 banks, scratch 2339.1 MiB, Attn=Dense-FP8, DSpark=ON, Audio=ON, Vision=ON, TTS=ON`).

### Key Changes Verified in `v0.4.1`

1. **DSpark-15 Markov head alignment (`+1.7×` to `+6.6×` real-world decode):**
   Fixed an off-by-one row index in `dspark_markov_conf_step` (`r = 0..14` writing `draft[1..15]` for a 16-row verify block instead of skipping `r = 0`). Previously every draft was shifted +1 token forward, causing structured JSON acceptance to collapse (`avg_accept=1.05`, `53.3 tok/s`) and limiting code/prose to `121–131 tok/s`. With alignment restored, DSpark-15 reaches `avg_accept=7.8–10.0` (up to `15/15` full blocks) on structured JSON and `2.6–3.2` on code/prose with exact greedy equivalence.
2. **Default attention changed to 100% Exact Dense FP8 (`dense_fp8`):**
   Two-hop long-context retrieval jumped from `2/24` (`8%`) in `v0.4.0` to `18/24` (`75%`) — including `6/6` at `16K`, `6/6` at `32K`, and `5/6` at `64K` (`17/18 = 94.4%` through `76K` prompt tokens). Unused `SMQ2-8` index buffers are no longer allocated in Dense mode, saving `1.26 GiB` KV memory and removing 10 kernel launches per decode step. `SMQ2-8` remains opt-in via `GLITTER_MINICPMO_SMQ2_ATTN=1`.
3. **Complete OpenAI & benchmark serving surface:**
   - `POST /tokenize` (and `/v1/tokenize`) returning `tokens`, `count`, `max_model_len`.
   - `/v1/completions` returning `object: "text_completion"` and `choices[0].text` (JSON and SSE), accepting string prompts, integer token-ID arrays, and bounded `repeat_token`+`count` with pre-allocation bounds checking (`400` on OOB tokens or `count > max_ctx`).
   - Exact target-model prompt logprobs (`echo: true` + `logprobs` and `prompt_logprobs: 0..20`, `0.000000` max drift) and generated chat output `logprobs` + `top_logprobs` + raw `bytes` (RFC 3629 UTF-8 sanitized display tokens).
   - Request controls: `ignore_eos`, `reasoning_effort` (`none`/`minimal`/`off`/`low`/`medium`/`high`/`xhigh`/`default`), fixed-bank `cache_salt` isolation, `response_format` (`json_object`/`json_schema` forwarded into system prompt), and explicit `400` rejection of unsupported parameters (`n!=1`, `best_of!=1`, `use_beam_search`, `suffix`, `guided_*`).
   - Strict model alias validation (`404` on unknown model for streaming and non-streaming).
   - Collision-free per-request completion IDs (`chatcmpl-...`, `cmpl-...`) consistent across SSE chunks and namespaced tool-call IDs (`call_<req>_<idx>`).
   - Plain-BPE split `<tool_call>` / `</tool_call>` and `</think>` detection in `MiniCpmoSseStreamer`, `\uXXXX` + UTF-16 surrogate pair unescaping on assistant tool replay, schema-aware strict JSON XML tool argument parsing, and configurable repeated-tool-call loop guard (`GLITTER_MINICPMO_TOOL_LOOP_LIMIT`, default `3`).

### RigMark Protocol 5 `decode5` (`effort=low`, 5 Runs per Lane, 15/15 Gates)

| Lane | `v0.4.0` Median | **`v0.4.1` Median** | Median Time-to-Last | Output Tokens (5 runs) | Gates |
|---|---:|---:|---:|---|---:|
| `code` | `131.0 tok/s` | **`227.4 tok/s`** | `7.31 s` | `[1883, 1932, 1591, 1436, 2001]` | **5 / 5** |
| `prose` | `121.3 tok/s` | **`216.3 tok/s`** | `10.16 s` | `[2068, 2178, 2141, 2319, 2204]` | **5 / 5** |
| `structured` | `53.3 tok/s` | **`351.7 tok/s`** | `4.84 s` | `[1800, 1261, 1824, 1679, 1350]` | **5 / 5** |

### Exact-Depth Dense FP8 Prefill & Warm Replay (`/v1/completions`, Token-ID Arrays, `cache_salt`)

| Depth (tokens) | Cold Cached | Cold Engine Prefill | Cold End-to-End | Cold Wall | Warm Cached | Warm Replay Wall |
|---:|---:|---:|---:|---:|---:|---:|
| `8,192` | `0` | **`18,540 tok/s`** | `18,417 tok/s` | `0.445 s` | `8,191` | **`13.0 ms`** |
| `32,768` | `0` | **`16,691 tok/s`** | `16,642 tok/s` | `1.969 s` | `32,767` | **`18.3 ms`** |
| `65,536` | `0` | **`12,841 tok/s`** | `12,813 tok/s` | `5.115 s` | `65,535` | **`24.7 ms`** |
| `131,072` | `0` | **`8,477 tok/s`** | `8,465 tok/s` | `15.484 s` | `131,071` | **`36.4 ms`** |
| `262,080` | `0` | **`5,153 tok/s`** | `5,148 tok/s` | `50.911 s` | `262,079` | **`68.0 ms`** |

### Two-Hop Needles, Teacher-Forced Fidelity, Compliance & Concurrency (`v0.4.1`)

- **Two-Hop Needles (`effort=low`, 24 cases):** **`18 / 24` (`75.0%`)** in `204.6 s` (`16K`: `6/6`, median `19,101` tok; `32K`: `6/6`, median `38,141` tok; `64K`: `5/6`, median `76,221` tok; `128K`: `1/6`, median `144,561` tok).
- **Fidelity (`echo` mode, `skip_tokens=32`):** **`0` non-finite** across `55,671` scored tokens (`16.74 s`). `short` (46 chunks, `24,205` tok): `mean_nll=1.710075`, `ppl=5.5294`. `long_32k` (`31,498` prompt / `31,466` scored tok): `mean_nll=0.850456`, `ppl=2.3407`. Overall: `mean_nll=1.224207`, `ppl=3.4015`.
- **Compliance (`effort=low`, `262144` ctx):** **`10 / 11`** (`text`, `chat`, `tools`, `streaming_tools`, `reasoning`, `thinking_toggle`, `structured`, `context`, `completions`, `cached_tokens` PASS; `vision` names the correct color inside a two-sentence explanation under `thinking=true` and passes exact single-word checks with `thinking=false`).
- **Steady-State `B = 8` Concurrency (`1,600` tokens across 8 default slots, `ignore_eos=true`):** **`374.2 tok/s` aggregate** (`47.2 tok/s` median stream, `4.28 s` wall).
- **Smoke & API Controls:** `minicpmo_tests` (`ALL MINICPMO TESTS PASSED` on macOS & GB10 CUDA), `install/smoke.py` (`ALL SPARKOMNI SMOKE TESTS PASSED`, `B=4` `215.1 tok/s`, Bank-0 duplex pin `409`, duplex step & lock-free barge-in).

## 2026-12-31 (`v0.4.0`) — 20K Prefill & Roofline SM121 Decode Across 262K

SparkOmni `v0.4.0` pushes GB10 SM121 close to hardware memory and tensor-core roofline across
the full `1K → 262,144` context curve with **zero accuracy regression** (`6/6` 262K NIAH,
`7/9` 64K QGate `SMQ2-8` vs `6/9` Dense baseline, `KL = 0.0599` vs original pre-FMA Dense
reference, `0.000000` repeat delta, 100% cross-process determinism):

- **20K-Class Prefill (`17.5K` sustained across all `262K` = `15.0 s`, `2.06×` faster than `v0.3.0`):**
  Mega-fused DV=128 GDN prefill (`gdn_chunk_tc_dv128.cu`: conv1d + WY TC + gated RMSNorm +
  swizzled NVFP4 output in one launch), SM121 W4A4 MoE prefill (`moe_prefill_w4a4.cu`), NVFP4
  block-scaled cuBLASLt GEMMs (`--fmad=true` `IEEE_CUDA`), and faster `SMQ2-8` / Dense FP8
  FlashAttention-2 (even 100% Exact Dense FP8 prefill jumps `+82%` to `5,081 tok/s` at 262K!).
- **Roofline Decode & Verify (`125.6 → 99.8 tok/s` `K=1` across 262K; up to `202.4 tok/s` `DSpark-15`):**
  - Direct Split-K=1 double-buffered `o_proj` + in-place residual add (`22.8 us`, zero FP32 partials) + `1.34 us` L2-hot offset RMSNorm
  - Wave-balanced 48-CTA single-launch BF16 router + parallel 4-warp softmax + top-8 + TC3 plan (exact 1 CTA/SM, zero wave tail)
  - `SMALL_M` (`M <= 8`) MoE TC3 specialization (`144` CTAs, `5.1 KB` SMEM, 2-item batched claims, hardware FP8×2 scale decode, `STACK:0`)
  - Zero-spill 256-thread BF16 GDN verify/decode (`18.7 us`, `STACK:0`)
  - Group-128 `uint4` persistent `lm_head_q2_screen_m8_k2048` (`95%` DRAM peak across 248K vocab) + 1-CTA-per-row `cand_topk`
  - Confidence-guided early exit in `DSpark-15`'s cooperative L2 FP8 Markov kernel + `M > 8` cliff-aware `choose_verify_k`
- **Live GB10 Power & Clocks:** `nvidia-smi` telemetry during the RC suite recorded **`93.36 W` peak / `72.85 W` avg active** (`105.40 W` peak board under unlocked `sparkgov`), **`2,600–2,606 MHz` SM clock**, max **`77°C`**, zero thermal throttling.

### Full 1K → 262,144 (`256K`) Context Curve (`chunk=16384`, 32-tok `K=1` Decode)

Command: `./minicpmo_bench --pack ~/models/minicpmo-5.5-nvfp4.sparkle --mode ctx256k --max-ctx 262144 --chunk 16384`
Startup telemetry: `Loaded in 5189.4 ms (weights 21.47 GiB, KV 16.08 GiB across 8 banks, scratch 2339.1 MiB, Attn=SMQ2-FP8, DSpark=ON, Audio=ON, Vision=ON, TTS=ON)`.

| Context Length | Default `SMQ2-8` Prefill | Default `SMQ2-8` Decode (`K=1`) | Exact Dense FP8 Prefill | Exact Dense FP8 Decode (`K=1`) | BF16 Baseline Decode |
|---:|---:|---:|---:|---:|---:|
| 1,024 *(cold)* | 110.8 ms (**9,238 tok/s**) | **123.28 tok/s** *(8.11 ms/tok)* | 105.9 ms (9,674 tok/s) | **125.58 tok/s** *(7.96 ms/tok)* | 114.5 tok/s |
| 4,096 | 226.8 ms (**18,057 tok/s**) | **120.79 tok/s** *(8.28 ms/tok)* | 223.5 ms (18,323 tok/s) | 121.36 tok/s *(8.24 ms/tok)* | 109.2 tok/s |
| 8,192 | 405.8 ms (**20,188 tok/s**, cold peak **20,300**) | **115.11 tok/s** *(8.69 ms/tok)* | 408.4 ms (20,058 tok/s) | 118.56 tok/s *(8.43 ms/tok)* | 103.4 tok/s |
| 16,384 | 819.3 ms (**19,996 tok/s**, cold peak **20,112**) | **113.64 tok/s** *(8.80 ms/tok)* | 815.0 ms (20,102 tok/s) | 113.71 tok/s *(8.79 ms/tok)* | 95.8 tok/s |
| 32,768 | 1,695.7 ms (**19,325 tok/s**, **1.14×**) | **113.53 tok/s** *(8.81 ms/tok, **1.10×**)* | 1,939.7 ms (16,893 tok/s) | 103.16 tok/s *(9.69 ms/tok)* | 84.8 tok/s |
| 65,536 | 3,489.8 ms (**18,780 tok/s**, **1.46×**) | **110.13 tok/s** *(9.08 ms/tok, **1.22×**)* | 5,106.1 ms (12,835 tok/s) | 90.26 tok/s *(11.08 ms/tok)* | 67.2 tok/s |
| 131,072 | 7,137.4 ms (**18,364 tok/s**, **2.16×**) | **106.32 tok/s** *(9.41 ms/tok, **1.51×**)* | 15,383.3 ms (8,520 tok/s) | 70.57 tok/s *(14.17 ms/tok)* | 48.0 tok/s |
| **262,080 (`256K`)** | 14,989.9 ms (**17,484 tok/s**, **3.44×**) | **99.02 tok/s** *(10.10 ms/tok, **1.97×**)* | 51,577.3 ms (5,081 tok/s) | 50.25 tok/s *(19.90 ms/tok)* | 31.5 tok/s |
| Warm Hit @262K (+16 tok) | 39.68 ms | **99.84 tok/s** (**1.93× Dense · 3.17× BF16**) | 218.44 ms | 51.71 tok/s *(1.64× BF16)* | 31.5 tok/s |

### 2026-12-31 (`v0.3.0`) — Paired Long-Context Quality & `SMQ2-8` Baseline Design

**How `SMQ2-8` preserves Dense-grade accuracy:**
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

### 6 / 6 Single-Needle NIAH Verification (`v0.4.0`, `SMQ2-8` Default, `16K → 245,049` Tokens)

| Case | Prompt Tokens | Prefill Speed | Result |
|---|---:|---:|---:|
| 16K @ 20% depth | 16,433 | `18,165 tok/s` | **PASS** |
| 32K @ 50% depth | 32,833 | `18,534 tok/s` | **PASS** |
| 64K @ 35% depth | 65,593 | `18,629 tok/s` | **PASS** |
| 131K @ 15% depth | 131,114 | `18,227 tok/s` | **PASS** |
| 245K @ 10% depth | 245,049 | `17,707 tok/s` | **PASS** |
| 245K @ 50% depth | 245,049 | `17,650 tok/s` | **PASS** |

### Short-Context Decode & DSpark-15 Speculative Decoding (`v0.4.0`, CUDA-Graphed)

| Mode / Workload | Throughput | Notes |
|---|---:|---|
| Serial `K=1` CUDA-Graphed (`L=35..1024`) | **123.3 – 125.6 tok/s** | `7.96–8.11 ms/tok` (~88% of GB10 238 GB/s DRAM roofline) |
| DSpark-15 Speculative — Prose (`gen=64`, FP8 / NVFP4 Hot-49K) | **174.1–178.8 / 194.9–202.4 tok/s** | `avg_accept=2.52–2.74`, `avg_k=4.09–4.20`, 100% lossless greedy verify |
| DSpark-15 Speculative — Prose (`gen=128`, FP8 Hot-49K default) | **155.6 – 159.0 tok/s** | `avg_accept=2.12`, `avg_k=3.65`, `propose=1.42 ms` |
| DSpark-15 Speculative — Fibonacci / Python (`gen=128`) | **160.1 – 166.2 tok/s** | `avg_accept=2.54`, `avg_k=5.10` |
| DSpark-15 Speculative — C++20 Ring Buffer (`gen=128`) | **142.1 – 145.3 tok/s** | `avg_accept=1.97`, `avg_k=3.98`, `copy=3` |
| DSpark-15 Speculative — Structured JSON (`gen=128`) | **146.1 – 149.4 tok/s** | `avg_accept=2.78`, `copy=4` |

### Omnimodal & Full-Duplex 1 Hz TDM Latencies (Warm, Single GB10)

| Module | Latency | Output |
|---|---:|---|
| Whisper-Medium 24L Audio Encoder (1.0 s 16 kHz PCM) | **6.76 ms** | 10 audio tokens |
| MiniCPMV4_7 27L Vision + WindowMerger + Resampler (448×448) | **43.49 ms** | 64 visual tokens (8×8, 3D Canvas M-RoPE) |
| MiniCPMTTS 20L Llama-768 Acoustic LM (CUDA-Graphed) | **46.58 ms** | 25 acoustic codes (1.0 s speech @ 25 Hz) |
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

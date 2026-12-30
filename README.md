<!-- SPDX-License-Identifier: Apache-2.0 -->
<p align="center"><img src="docs/assets/banner.png" alt="SparkOmni: MiniCPM-o 5.5 35B full-duplex omni-to-omni AI on one NVIDIA DGX Spark with Glitter — 13.5K tok/s flat prefill and 110 tok/s flat decode through 262,144 tokens, 159 tok/s DSpark-15, and 23x RT 24 kHz voice." width="100%"></p>

# SparkOmni

**Run full-duplex vision, speech, and 24 kHz voice locally on one NVIDIA DGX Spark.**
Send live video frames, microphone audio, HD images, or 256K-token prompts to one native
C++20/CUDA SM121 server (`glitter serve-sparkomni`) launching with **MiniCPM-o 5.5**
(`35B-A3B` MoE, NVFP4, Apache-2.0), and connect immediately with the built-in
**Live Studio** web demo client or CLI.

- **Flat 262,144 (`256K`) context — zero cliff on prefill or decode.** `13,019–13,544 tok/s`
  prefill and `110–122 tok/s` serial `K=1` decode (`3.51×` faster than BF16 at 262K),
  with **6/6 Needle-in-a-Haystack PASS** (`16K → 245,049` tokens) while both block-sparse
  prefill and block-sparse decode are active.
- **Full-duplex 1 Hz TDM omni-to-omni.** Simultaneous camera + 16 kHz mic input, live
  `P(speak)` turn taking, `<1 ms` lock-free barge-in, native `Whisper-Medium 24L` audio
  (`6.84 ms`), `MiniCPMV4_7` HD vision (`46.04 ms`), CUDA-graphed `MiniCPMTTS` (`47.83 ms`),
  and streaming 24 kHz `Token2Wav` voice synthesis (`23.1×` real time).
- **Ready-to-run demo client included.** Start the server with `./start.sh` and open
  `http://127.0.0.1:8080` for the glassmorphic **SparkOmni Live Studio** (live duplex
  camera/mic call, barge-in button, voice cloning, HD image/audio chat, and one-click
  16K–245K NIAH tests) — zero frontend build step, zero third-party Python dependencies.

<p align="center">
  <img src="docs/assets/demo-duplex.gif" alt="Live 1x real-time full-duplex video and 24 kHz English voice conversation on one DGX Spark with <1 ms barge-in." width="88%">
</p>

## Results on one DGX Spark (GB10 / SM121)

Zero TensorRT. Zero CUTLASS. Zero Python in the inference hot path. Every number below
was measured live on one idle NVIDIA DGX Spark (`GB10`, 48 SMs, 128 GB UMA) — see
[results/README.md](results/README.md) for raw command receipts.

| Context Length | Prefill Throughput | Serial `K=1` Decode *(Default Sparse-4K FP8)* | Exact Dense FP8 Decode *(`DENSE_DECODE=1`)* | BF16 Baseline |
|---:|---:|---:|---:|---:|
| 1,024 *(cold)* | 8,325 tok/s *(123 ms)* | **122.4 tok/s** *(8.17 ms/tok)* | 122.1 tok/s | 114.5 tok/s |
| 4,096 | **12,255 tok/s** *(334 ms)* | **117.1 tok/s** *(8.54 ms/tok)* | 119.5 tok/s | 109.2 tok/s |
| 16,384 | **13,544 tok/s** *(1.21 s)* | **116.0 tok/s** *(8.62 ms/tok)* | 110.7 tok/s | 95.8 tok/s |
| 65,536 | **13,418 tok/s** *(4.88 s)* | **113.9 tok/s** *(8.78 ms/tok)* | 88.5 tok/s | 67.2 tok/s |
| 131,072 | **13,255 tok/s** *(9.89 s)* | **112.6 tok/s** *(8.88 ms/tok)* | 70.4 tok/s | 48.0 tok/s |
| **262,080 (`256K`)** | **13,019 tok/s** *(20.1 s)* | **109.4–110.7 tok/s** (**3.51×**) | **50.1–52.4 tok/s** (**1.66×**) | 31.5 tok/s |

- **6 / 6 Needle-in-a-Haystack PASS (`16K` → `245,049` tokens):** Exact passcode retrieval at
  `10%–50%` depth with bounding-box block-sparse FP8 prefill AND decode active (`13,022–13,251 tok/s` prefill).
- **DSpark-15 Speculative Decode (`Hot-49K` FP8 + L2 FP8 Markov + Dual-SAM Copy):**
  **138–141 tok/s** Prose, **142–159 tok/s** Python/Code, **130–134 tok/s** C++20, **120–129 tok/s** JSON.
- **Full-Duplex 1 Hz TDM Pipeline:** `Whisper-Medium 24L` **`6.84 ms`** / 1 s PCM ·
  `MiniCPMV4_7 27L` **`46.04 ms`** / 448×448 frame · `MiniCPMTTS 20L` **`47.83 ms`** / 1 s speech ·
  streaming `Token2Wav` 24 kHz vocoder **`173.1 ms`** / 4 s speech (**`23.1×` RT**).

<p align="center"><img src="docs/assets/hero-benchmarks.png" alt="SparkOmni throughput curves across 1K to 262,144 tokens on one NVIDIA DGX Spark." width="100%"></p>

<p align="center">
  <img src="docs/assets/demo-vision.gif" alt="Live Omnimodal Blitz: HD dynamic-slice vision reading distant highway signs, native Whisper-24L English speech transcription, and 159 tok/s DSpark-15 code generation." width="48%">
  &nbsp;
  <img src="docs/assets/demo-256k.gif" alt="Live 65K Needle-in-a-Haystack extraction at 13,300+ tok/s prefill and 119 tok/s decode alongside the verified flat 4K-to-262,144 context curve." width="48%">
</p>

## Quickstart

You need one NVIDIA DGX Spark (`GB10`, SM121), the Glitter binary built at the commit pinned
in [install/glitter-source.json](install/glitter-source.json), and the packed NVFP4 checkpoint
(`minicpmo-5.5-nvfp4.sparkle`, ~21.5 GiB).

```bash
git clone https://github.com/Enntity/sparkomni.git
cd sparkomni

# Start the native Glitter SM121 server (:8018) + Live Studio demo client (:8080)
./start.sh
```

Then open **`http://127.0.0.1:8080`** in Chrome or Safari.

- **Add live 24 kHz English voice output (optional):**
  ```bash
  docker build -f install/Dockerfile.token2wav -t sparkomni-token2wav:latest .
  TOKEN2WAV_DOCKER=1 TOKEN2WAV_REF_WAV=/path/to/ref_audio_en.wav ./start.sh
  ```
- **Connect the demo client to an already-running server:**
  ```bash
  BACKEND_URL=http://127.0.0.1:8018 ./start.sh client
  ```
- **Run the smoke test or terminal client:**
  ```bash
  ./start.sh smoke
  ./start.sh cli
  ./start.sh cli --image photo.png "Read the street signs in this photo."
  ./start.sh cli --duplex-video clip.mp4 --save-wav reply.wav
  ./start.sh stop
  ```

### Built-in Demo Client (`web/index.html`)

The gateway serves the standalone **SparkOmni Live Studio** client at `/` with zero build tools:
- **Live Duplex:** Stream webcam + 16 kHz microphone (or drop a local MP4/WAV), watch live
  `P(speak)` turn-taking, hear streaming 24 kHz Token2Wav audio, swap voices with zero-shot
  reference cloning, and trigger `<1 ms` **Barge-In**.
- **Omni Chat · 256K Workbench:** Attach HD images, WAV speech, or long documents, toggle
  **DSpark-15** and **Think**, watch the live 262K KV context meter, and run one-click live
  **16K / 64K / 131K / 245K NIAH** benchmarks.
- **Standalone Demo Stages (`/demo/*`):** Live dashboards for
  [Omnimodal Blitz](demo/omni_blitz.html), [Live Film Vision](demo/live_cinema.html),
  and [262K Context Warp](demo/warp_256k.html).

### Call the API directly

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "sparkomni",
    "dspark": true,
    "messages": [{"role": "user", "content": "Explain why flat 256K decode matters on a single desktop GPU."}]
  }'
```

## API Surface

| Endpoint | Description |
|---|---|
| `GET /health` | Engine readiness, KV/scratch telemetry, active modules & Token2Wav status |
| `GET /v1/models` | OpenAI-compatible model listing (`sparkomni`) |
| `POST /v1/chat/completions` | OpenAI-compatible chat + SSE streaming (`image_url`, `input_audio`, `enable_thinking`, `dspark`) |
| `POST /v1/duplex/prepare` | Initialize full-duplex TDM session with system prompt |
| `POST /v1/duplex/step` | Simultaneous 1.0 s video frame + 16 kHz audio tick -> `p_speak`, text, 25 Hz codes, 24 kHz WAV |
| `POST /v1/duplex/barge_in` | Lock-free `<1 ms` interrupt (clears TTS/vocoder state and yields the floor) |
| `POST /v1/duplex/voice` | Live zero-shot Token2Wav voice cloning from a reference WAV |
| `POST /v1/audio/speak` | Direct 24 kHz WAV synthesis from text or acoustic codes |
| `POST /v1/reset` | Clear KV cache & GDN recurrent state |

## Runtime Precision Toggles

| Environment Variable | Effect |
|---|---|
| *(default)* | Bounding-box block-sparse FP8 prefill (`13K+ tok/s`) + block-sparse FP8 decode (`110–122 tok/s` flat to 262K, 6/6 NIAH PASS) |
| `GLITTER_MINICPMO_DENSE_DECODE=1` | Exact full-context FP8 KV decode (`50–122 tok/s` across 262K) |
| `GLITTER_MINICPMO_DENSE_PREFILL=1` | Exact full-context FP8 KV prefill |
| `GLITTER_MINICPMO_BF16_ATTN=1` | Pure BF16 KV attention parity mode |

## Repository Layout

- `start.sh` — One-command launcher (`start`, `client`, `stop`, `status`, `smoke`, `cli`).
- `web/index.html` — Built-in **SparkOmni Live Studio** demo client (zero build step).
- `gateway/omni_gateway.py` — Zero-dependency HTTP/SSE duplex proxy + Token2Wav streaming bridge.
- `gateway/token2wav_service.py` & `install/Dockerfile.token2wav` — Stateful 24 kHz streaming Token2Wav vocoder service (`23× RT`).
- `clients/sparkomni_cli.py` — Terminal REPL, vision/audio/duplex MP4 runner, and WAV synthesizer.
- `demo/` — Live demo dashboards (`omni_blitz.html`, `live_cinema.html`, `warp_256k.html`), capture harness (`record_demos.py`), and Enntity Labs arcade derez outro (`outro.py`).
- `docs/assets/` — Arcade repo banner (`banner.png`), social preview (`social-preview.jpg`), benchmark chart, and live demo GIFs.
- `install/smoke.py` & `install/glitter-source.json` — Smoke test suite and pinned Glitter SM121 engine revision.
- `results/README.md` — Verified benchmark receipts on one NVIDIA DGX Spark.

## License

Apache-2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE), [SECURITY.md](SECURITY.md), and [CITATION.cff](CITATION.cff).

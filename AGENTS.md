<!-- SPDX-License-Identifier: Apache-2.0 -->
# Working in SparkOmni

SparkOmni is the native full-duplex omni-to-omni inference server and live
studio client on one NVIDIA DGX Spark (GB10 / SM121), built on the
[Glitter](https://github.com/Enntity/glitter) C++20/CUDA runtime and launching
with `openbmb/MiniCPM-o-5_5` (`35B-A3B` MoE, `256K` context, Whisper-Medium 24L
audio, MiniCPMV4_7 27L vision + HD slicing + 3D Canvas M-RoPE, CUDA-graphed 20L
MiniCPMTTS + Token2Wav voice synthesis, and DSpark-15 speculative decoding).

- Keep it clean and reproducible: one entry point (`start.sh`), native Glitter
  server (`glitter serve-sparkomni`), lightweight media/vocoder gateway
  (`gateway/omni_gateway.py`), single-file live studio (`web/index.html`), CLI
  client (`clients/sparkomni_cli.py`), and verifiable receipts under `results/`.
- Pin Glitter core revisions in `install/glitter-source.json`.
- Every performance or accuracy claim needs receipts under `results/`.
- Never commit weights, `.glit` packs, `.pt`/`.onnx` vocoder files, private
  hostnames, user names, IPs, or credentials.
- New files carry an SPDX header (`SPDX-License-Identifier: Apache-2.0`).
- Credit upstream projects and models in `NOTICE`.

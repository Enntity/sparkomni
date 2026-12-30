<!-- SPDX-License-Identifier: Apache-2.0 -->
# Contributing

Issues and pull requests are welcome.

- **SparkOmni Gateway, Live Studio demo client, CLI, Token2Wav bridge, install, docs:**
  open a pull request here. Syntax-check Python files (`python3 -m py_compile gateway/*.py clients/*.py install/*.py`) and run `./start.sh smoke` against a live server.
- **Glitter core runtime & SM121 Sparkle (`glitter_sparkle_minicpmo`):**
  pinned in [install/glitter-source.json](install/glitter-source.json).
- **Benchmark results:** add a dated report under `results/` with raw command receipts and hardware details rather than overwriting historical receipts.

By contributing you agree that your contribution is licensed under Apache-2.0.

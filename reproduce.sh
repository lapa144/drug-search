#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

python=python3
if [[ -x .venv/bin/python ]]; then
    python=.venv/bin/python
fi

"$python" -m src.download
"$python" -m src.parse
"$python" -m src.index
mkdir -p results
"$python" -m src.eval_bm25

"$python" -m src.chunk
"$python" -m src.embed
"$python" -m src.eval_dense
"$python" -m src.tune
"$python" -m src.eval_neural

# Время зависит от компьютера. Сохраняем новый замер отдельно от отчёта команды.
"$python" -m src.latency | tee data/latency.md

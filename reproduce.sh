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

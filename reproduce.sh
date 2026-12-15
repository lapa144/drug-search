#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Один seed для NumPy, PyTorch, Ollama и бутстрэпа.
export SEED="${SEED:-20260605}"
export PYTHONHASHSEED="$SEED"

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

# CP4: RAG. Нужен запущенный Ollama, модель скачивается при первом запуске.
if ! command -v ollama >/dev/null; then
    echo "Ollama not found. Install it from https://ollama.com and run ./reproduce.sh again." >&2
    exit 1
fi
if ! ollama list >/dev/null 2>&1; then
    echo "Ollama server is not running. Start it with 'ollama serve'." >&2
    exit 1
fi
model=$("$python" -c "from src.llm import MODEL; print(MODEL)")
ollama show "$model" >/dev/null 2>&1 || ollama pull "$model"
"$python" -m src.facts
"$python" -m src.eval_rag

# Время зависит от компьютера. Сохраняем новый замер отдельно от отчёта команды.
"$python" -m src.latency | tee data/latency.md

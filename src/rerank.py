import json

import numpy as np
import torch
from sentence_transformers import CrossEncoder

from .chunk import CHUNKS_PATH
from .embed import SEED
from .search import top_k


TOP_N = 100
MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def load_reranker():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    return CrossEncoder(MODEL, revision=REVISION)


def rerank(model, query, passages, batch_size=32):
    """passages — словарь doc_id → текст выбранного фрагмента."""
    if not passages:
        return []
    pairs = [(query, text) for text in passages.values()]
    values = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
    scores = dict(zip(passages, map(float, np.asarray(values).reshape(-1)), strict=True))
    if not np.isfinite(list(scores.values())).all():
        raise ValueError("Invalid cross-encoder score")
    return top_k(scores, len(scores))


def load_texts():
    with CHUNKS_PATH.open(encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def rerank_hybrid(model, query, hybrid, best, texts):
    # Один и тот же критерий выбора фрагмента для всех кандидатов.
    passages = {d: texts[best[d]] for d in hybrid[:TOP_N]}
    return rerank(model, query, passages)

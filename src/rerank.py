import numpy as np
import torch
from sentence_transformers import CrossEncoder

from .embed import SEED
from .search import top_k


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

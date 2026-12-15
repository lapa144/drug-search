def rrf(bm25_ranking, dense_ranking, k=60):
    """Каждая выдача добавляет 1 / (k + позиция). Позиции начинаются с 1."""
    if k < 0:
        raise ValueError("k must be nonnegative")
    scores = {}
    for ranking in (bm25_ranking, dense_ranking):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (k + rank)
    return scores

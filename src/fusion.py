def rrf(bm25_ranking, dense_ranking, k=60):
    """Каждая выдача добавляет 1 / (k + позиция). Позиции начинаются с 1."""
    if k < 0:
        raise ValueError("k must be nonnegative")
    scores = {}
    for ranking in (bm25_ranking, dense_ranking):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (k + rank)
    return scores


def min_max(scores):
    if not scores:
        return {}
    low, high = min(scores.values()), max(scores.values())
    if low == high:
        return {d: 0.0 for d in scores}
    return {d: (s - low) / (high - low) for d, s in scores.items()}


def convex(bm25, dense, alpha=0.5):
    """Нормируем оценки внутри запроса. Для отсутствующих документов берём 0."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    if alpha == 0:
        return min_max(dense)
    if alpha == 1:
        return min_max(bm25)
    docs = bm25.keys() | dense.keys()
    b = min_max({doc: bm25.get(doc, 0.0) for doc in docs})
    d = min_max({doc: dense.get(doc, 0.0) for doc in docs})
    return {doc: alpha * b[doc] + (1 - alpha) * d[doc] for doc in docs}

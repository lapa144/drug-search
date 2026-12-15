from .embed import embeddings
from .search import top_k


def dense_scores(ids, chunk_emb, query_emb):
    """Векторы единичные, поэтому скалярное произведение равно косинусу."""
    similarities = chunk_emb @ query_emb
    scores = {}
    best = {}
    for row, ((doc_id, _), score) in enumerate(zip(ids, similarities, strict=True)):
        if doc_id not in scores or score > scores[doc_id]:
            scores[doc_id] = float(score)
            best[doc_id] = row
    return scores, best


def dense_runs():
    ids, chunks = embeddings("chunk")
    qids, queries = embeddings("query")
    for qid, query in zip(qids, queries, strict=True):
        scores, best = dense_scores(ids, chunks, query)
        yield qid, scores, best


def dense_top_k(k=10):
    return {qid: [d for d, _ in top_k(scores, k)] for qid, scores, _ in dense_runs()}


if __name__ == "__main__":
    for qid, scores, _ in dense_runs():
        print(qid, *[f"{doc_id[:13]} ({score:.4f})" for doc_id, score in top_k(scores)])

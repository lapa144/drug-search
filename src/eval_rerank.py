from .embed import read_queries
from .eval_dense import base_scores
from .fusion import rrf
from .pool import extend_pool
from .rerank import TOP_N, load_reranker, load_texts, rerank_hybrid
from .search import ranked


def get_rankings():
    queries = read_queries()
    model = load_reranker()
    texts = load_texts()
    bm25, dense, hybrid, reranked = {}, {}, {}, {}
    for q, b, d, best in base_scores():
        bm25[q], dense[q] = ranked(b), ranked(d)
        hybrid[q] = ranked(rrf(bm25[q], dense[q]))
        head = rerank_hybrid(model, queries[q], hybrid[q], best, texts)
        # За пределами первых 100 мест сохраняем порядок RRF для AP и RR.
        reranked[q] = [doc for doc, _ in head] + hybrid[q][TOP_N:]
    return {"BM25": bm25, "Dense": dense, "Hybrid": hybrid, "Hybrid + rerank": reranked}


def main():
    runs = get_rankings()
    for name in ("Hybrid", "Hybrid + rerank"):
        print(name, "new pairs:", extend_pool(runs[name]))


if __name__ == "__main__":
    main()

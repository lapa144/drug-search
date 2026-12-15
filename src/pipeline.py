import argparse
import sys
from pathlib import Path
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bm25 import bm25_scores
from src.dense import dense_scores
from src.embed import embeddings, encode_queries, load_encoder
from src.fusion import rrf
from src.index import load_index
from src.rerank import TOP_N, load_reranker, load_texts, rerank_hybrid
from src.search import ranked


class Pipeline:
    def __init__(self):
        self.index, self.lengths, self.avgdl = load_index()
        self.encoder = load_encoder()
        self.ids, self.vectors = embeddings("chunk", self.encoder)
        self.texts = load_texts()
        self.reranker = load_reranker()

    def search(self, query, k=10, *, timings=None, vector=None, rerank=True):
        """Возвращает до k документов с фрагментами, которые оценивал MiniLM.

        vector заменяет вектор запроса для dense, например вектор HyDE.
        При rerank=False возвращаем порядок RRF и его оценки.
        """
        if not 1 <= k <= TOP_N:
            raise ValueError(f"k must be between 1 and {TOP_N}")
        if not query.strip():
            return []
        start = perf_counter()
        bm25 = ranked(bm25_scores(self.index, self.lengths, query, avgdl=self.avgdl))
        after_bm25 = perf_counter()
        if vector is None:
            vector = encode_queries(self.encoder, [query])[0]
        after_encoder = perf_counter()
        dense, best = dense_scores(self.ids, self.vectors, vector)
        dense = ranked(dense)
        after_dense = perf_counter()
        fused = rrf(bm25, dense)
        hybrid = ranked(fused)
        after_rrf = perf_counter()
        if rerank:
            head = rerank_hybrid(self.reranker, query, hybrid, best, self.texts)
        else:
            head = [(d, fused[d]) for d in hybrid[:TOP_N]]
        results = []
        for doc_id, score in head[:k]:
            row = best[doc_id]
            text = self.texts[row]
            results.append({
                "doc_id": doc_id,
                "display_name": text.split("\n", 1)[0],
                "chunk_id": self.ids[row][1],
                "text": text,
                "score": score,
            })
        if timings is not None:
            end = perf_counter()
            timings.update({
                "BM25": after_bm25 - start,
                "BGE": after_encoder - after_bm25,
                "Dense": after_dense - after_encoder,
                "RRF": after_rrf - after_dense,
                "MiniLM": end - after_rrf,
                "Итого": end - start,
            })
        return results


def main():
    parser = argparse.ArgumentParser(description="Hybrid search over openFDA labels")
    parser.add_argument("query", help="Search query in quotes")
    args = parser.parse_args()
    results = Pipeline().search(args.query)
    if not results:
        print("No results found.")
    for rank, row in enumerate(results, 1):
        print(f"{rank:2}. {row['score']:8.4f}  {row['doc_id'][:13]}  {row['display_name']}")


if __name__ == "__main__":
    main()

import argparse
import sys
from pathlib import Path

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

    def search(self, query, k=10):
        """Возвращает до k документов с фрагментами, которые оценивал MiniLM."""
        if not 1 <= k <= TOP_N:
            raise ValueError(f"k must be between 1 and {TOP_N}")
        if not query.strip():
            return []
        bm25 = bm25_scores(self.index, self.lengths, query, avgdl=self.avgdl)
        vector = encode_queries(self.encoder, [query])[0]
        dense, best = dense_scores(self.ids, self.vectors, vector)
        hybrid = ranked(rrf(ranked(bm25), ranked(dense)))
        head = rerank_hybrid(self.reranker, query, hybrid, best, self.texts)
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

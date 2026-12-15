import argparse
import json

if __package__:
    from .bm25 import bm25_scores
    from .index import DATA_DIR, load_index
else:
    from bm25 import bm25_scores
    from index import DATA_DIR, load_index


def top_k(scores, k=10):
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]


def ranked(scores):
    return [d for d, _ in top_k(scores, len(scores))]


def main():
    parser = argparse.ArgumentParser(description="BM25 search over openFDA labels")
    parser.add_argument("query", help="Search query in quotes")
    args = parser.parse_args()

    index, lengths, avgdl = load_index()
    scores = bm25_scores(index, lengths, args.query, avgdl=avgdl)
    if not scores:
        print("No results found.")
        return

    names = {}
    with (DATA_DIR / "corpus.jsonl").open(encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            names[doc["set_id"]] = doc["display_name"]

    for rank, (doc_id, score) in enumerate(top_k(scores), 1):
        print(f"{rank:2}. {score:8.4f}  {doc_id[:13]}  {names[doc_id]}")


if __name__ == "__main__":
    main()

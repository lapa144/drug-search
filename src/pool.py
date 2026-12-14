import csv
import json

if __package__:
    from .bm25 import bm25_scores
    from .index import DATA_DIR, load_index
    from .search import top_k
else:
    from bm25 import bm25_scores
    from index import DATA_DIR, load_index
    from search import top_k


ROOT = DATA_DIR.parent


def main():
    index, lengths, avgdl = load_index()
    docs = {}
    with (DATA_DIR / "corpus.jsonl").open(encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            docs[doc["set_id"]] = (doc["display_name"], doc["text"][:300])

    pool = []
    with (ROOT / "queries/queries.tsv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            scores = bm25_scores(index, lengths, row["text"], avgdl=avgdl)
            for doc_id, _ in top_k(scores, k=10):
                name, snippet = docs[doc_id]
                pool.append((row["qid"], doc_id, name, snippet))

    with (ROOT / "judging/pool.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_ALL)
        writer.writerow(["qid", "doc_id", "display_name", "snippet"])
        writer.writerows(pool)

    print("Pairs:", len(pool))


if __name__ == "__main__":
    main()

import argparse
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
POOL = ROOT / "judging/pool.tsv"


def bm25_top_k():
    index, lengths, avgdl = load_index()
    rankings = {}
    with (ROOT / "queries/queries.tsv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            scores = bm25_scores(index, lengths, row["text"], avgdl=avgdl)
            rankings[row["qid"]] = [d for d, _ in top_k(scores)]
    return rankings


def extend_pool(rankings):
    """Добавляем только новые пары. Оценки в qrels выставляет судья."""
    seen = set()
    if POOL.exists():
        with POOL.open(encoding="utf-8") as f:
            seen = {(r["qid"], r["doc_id"]) for r in csv.DictReader(f, delimiter="\t")}

    pairs = []
    for qid, ranking in rankings.items():
        for doc_id in ranking[:10]:
            if (qid, doc_id) not in seen:
                pairs.append((qid, doc_id))
                seen.add((qid, doc_id))
    if not pairs:
        return 0

    docs = {}
    with (DATA_DIR / "corpus.jsonl").open(encoding="utf-8") as f:
        for doc in map(json.loads, f):
            docs[doc["set_id"]] = (doc["display_name"], doc["text"][:300])
    rows = [(qid, doc_id, *docs[doc_id]) for qid, doc_id in pairs]
    with POOL.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_ALL)
        if f.tell() == 0:
            writer.writerow(["qid", "doc_id", "display_name", "snippet"])
        writer.writerows(rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    if args.dense:
        from .dense import dense_top_k
        rankings = dense_top_k()
    else:
        rankings = bm25_top_k()
    print("New pairs:", extend_pool(rankings))


if __name__ == "__main__":
    main()

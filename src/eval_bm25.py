import csv

if __package__:
    from . import metrics
    from .bm25 import bm25_scores
    from .index import DATA_DIR, load_index
    from .search import top_k
else:
    import metrics
    from bm25 import bm25_scores
    from index import DATA_DIR, load_index
    from search import top_k


ROOT = DATA_DIR.parent


def main():
    with (ROOT / "queries/queries.tsv").open(encoding="utf-8") as f:
        queries = {row["qid"]: row["text"] for row in csv.DictReader(f, delimiter="\t")}

    qrels = {qid: {} for qid in queries}
    with (ROOT / "judging/qrels.tsv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qrels[row["qid"]][row["doc_id"]] = int(row["rel"])

    index, lengths, avgdl = load_index()
    judged_ids = {doc_id for rels in qrels.values() for doc_id in rels}
    missing = judged_ids - lengths.keys()
    if missing:
        raise ValueError(
            f"index.pkl is missing {len(missing)} of the doc_id values in qrels.tsv, "
            f"including {min(missing)!r}. Check the openFDA snapshot."
        )

    k1, b = 1.2, 0.75
    rankings = {}
    ndcgs = []
    rows = []
    for qid, query in queries.items():
        scores = bm25_scores(index, lengths, query, k1, b, avgdl=avgdl)
        ranking = [doc_id for doc_id, _ in top_k(scores, k=len(scores))]
        rankings[qid] = ranking
        # Отдельный отчёт CP2 использует только исходный пул BM25.
        rels = {d: qrels[qid][d] for d in ranking[:10]}
        qrels[qid] = rels
        ndcg = metrics.ndcg_at_k(ranking, rels, k=10)
        ap = metrics.average_precision(ranking, rels)
        rr = metrics.reciprocal_rank(ranking, rels)
        ndcgs.append(ndcg)
        rows.append(f"| {qid} | {query} | {ndcg:.4f} | {ap:.4f} | {rr:.4f} |")

    mean_ndcg = sum(ndcgs) / len(ndcgs)
    map_score = metrics.mean_average_precision(rankings, qrels)
    mrr = metrics.mean_reciprocal_rank(rankings, qrels)
    print(f"nDCG@10 = {mean_ndcg:.4f}, MAP = {map_score:.4f}, MRR = {mrr:.4f}")

    report = [
        "# Оценка BM25",
        "",
        f"В корпусе {len(lengths)} инструкций. Усредняем метрики по всем {len(queries)} запросам.",
        "Здесь используем только оценки топ-10 BM25 по шкале от 0 до 2 (пул CP2).",
        "Для AP и RR считаем релевантными документы с оценкой 1 или 2.",
        "",
        "| k1 | b | nDCG@10 | MAP | MRR |",
        "| ---: | ---: | ---: | ---: | ---: |",
        f"| {k1} | {b} | {mean_ndcg:.4f} | {map_score:.4f} | {mrr:.4f} |",
        "",
    ]
    if all(qrels.get(q) and not any(qrels[q].values()) for q in ("9", "21")):
        report += [
            "> для q9 и q21 релевантные документы есть в корпусе (позиции 40+), "
            "но не попали в пул BM25; результаты расширенного пула приведены в [отчёте CP3](dense.md)",
            "",
            "Для обоих запросов IDCG@10 равна нулю. По принятому правилу nDCG@10 тоже равна нулю.",
            "Позиции документов приведены в [разборе ошибок](../docs/error_analysis.md).",
            "",
        ]
    if all(set(qrels.get(q, {}).values()) == {1} for q in ("12", "18")):
        report += [
            "У q12 и q18 все документы в пуле получили 1. Любой их порядок даёт nDCG@10 = 1, "
            "хотя ни один документ не отвечает на запрос полностью.",
            "",
        ]
    report += [
        "## Результаты по запросам",
        "",
        "| qid | Запрос | nDCG@10 | AP | RR |",
        "| ---: | --- | ---: | ---: | ---: |",
        *rows,
    ]
    (ROOT / "results/bm25.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

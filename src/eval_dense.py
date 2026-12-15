import csv
from statistics import mean

from . import metrics
from .bm25 import bm25_scores
from .dense import dense_runs
from .embed import read_queries
from .index import DATA_DIR, load_index
from .search import top_k


ROOT = DATA_DIR.parent


def load_qrels():
    qrels = {qid: {} for qid in read_queries()}
    with (ROOT / "judging/qrels.tsv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rels = qrels[r["qid"]]
            if r["doc_id"] in rels or r["rel"] not in ("0", "1", "2"):
                raise ValueError(f"Invalid judgment: {r}")
            rels[r["doc_id"]] = int(r["rel"])
    return qrels


def base_scores():
    queries = read_queries()
    index, lengths, avgdl = load_index()
    for qid, dense, best in dense_runs():
        if dense.keys() != lengths.keys():
            raise ValueError("Corpus and embeddings disagree. Rebuild the index and chunks.")
        bm25 = bm25_scores(index, lengths, queries[qid], avgdl=avgdl)
        yield qid, bm25, dense, best


def ranked(scores):
    return [d for d, _ in top_k(scores, len(scores))]


def base_pool(bm25, dense):
    # Фиксируем пул до реранкинга, чтобы воспроизвести шаги 6 и 9.
    qrels = load_qrels()
    return {
        q: {d: rels[d] for d in set(bm25[q][:10] + dense[q][:10])}
        for q, rels in qrels.items()
    }


def evaluate(rankings, qrels):
    rows = {}
    for q, rels in qrels.items():
        docs = rankings[q]
        rows[q] = (
            metrics.ndcg_at_k(docs, rels, 10),
            metrics.average_precision(docs, rels),
            metrics.reciprocal_rank(docs, rels),
        )
    return tuple(map(mean, zip(*rows.values()))), rows


def numbers(values):
    return " | ".join(f"{v:.4f}" for v in values)


def main():
    bm25, dense = {}, {}
    for q, b, d, _ in base_scores():
        bm25[q], dense[q] = ranked(b), ranked(d)
    qrels = base_pool(bm25, dense)
    b_avg, b_rows = evaluate(bm25, qrels)
    d_avg, d_rows = evaluate(dense, qrels)
    report = [
        "# BM25 и dense на общем пуле",
        "",
        f"Взяли объединение топ-10 двух методов для {len(qrels)} запросов, "
        f"всего {sum(map(len, qrels.values()))} пар до реранкинга.",
        "Для документов без оценки берём 0. AP и RR считаем по полной выдаче при rel ≥ 1.",
        "В [отчёте CP2](bm25.md) учитывались только первые десятки BM25.",
        "",
        "| Метод | nDCG@10 | MAP | MRR |",
        "| --- | ---: | ---: | ---: |",
        f"| BM25 | {numbers(b_avg)} |",
        f"| Dense | {numbers(d_avg)} |",
        "| Разница dense − BM25 | " + " | ".join(
            f"{d-b:+.4f}" for b, d in zip(b_avg, d_avg)
        ) + " |",
        "",
        "## Два лексических несовпадения",
        "",
    ]
    for q, explanation in [
        ("9", "Запрос содержит `dizzy`, в инструкциях встречается `dizziness`."),
        ("21", "Вместо `trimester` срок в инструкциях может быть указан в неделях."),
    ]:
        report.append(f"- **q{q}**. {explanation} nDCG@10 для BM25 и dense "
                      f"соответственно {b_rows[q][0]:.4f} и {d_rows[q][0]:.4f}.")
    report += [
        "",
        "## По запросам",
        "",
        "| qid | Запрос | BM25 nDCG@10 | AP | RR | Dense nDCG@10 | AP | RR |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for q, text in read_queries().items():
        report.append(f"| {q} | {text} | {numbers(b_rows[q])} | {numbers(d_rows[q])} |")
    (ROOT / "results/dense.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report[:15]))


if __name__ == "__main__":
    main()

import numpy as np

from .embed import SEED
from .eval_dense import ROOT, evaluate, load_qrels, numbers
from .eval_rerank import get_rankings


def compare(rows, base):
    """Парный бутстрэп разницы nDCG@10 по запросам."""
    delta = np.array([rows[q][0] - base[q][0] for q in rows])
    rng = np.random.default_rng(SEED)
    samples = rng.choice(delta, size=(10000, len(delta)), replace=True)
    lo, hi = np.percentile(samples.mean(axis=1), [2.5, 97.5])
    return f"{delta.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"


def main():
    qrels = load_qrels()
    runs = get_rankings()
    details = {}
    report = [
        "# Нейронный поиск на openFDA",
        "",
        f"Выгрузка от 15 декабря 2026 года. В [общем пуле](../docs/judging.md) "
        f"{sum(map(len, qrels.values()))} оценённых пар для {len(qrels)} запросов.",
        "Для AP и RR релевантна оценка ≥ 1. Полный ответ означает хотя бы одну "
        "оценку 2 в первой десятке. Для документов вне пула используем 0.",
        "После реранкинга топ-100 сохраняем остальную выдачу RRF для AP и RR.",
        "",
        "| Метод | nDCG@10 | MAP | MRR | Полный ответ в топ-10 | Оценено в топ-10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, run in runs.items():
        avg, details[name] = evaluate(run, qrels)
        hits = 0
        judged = 0
        for q, docs in run.items():
            first = docs[:10]
            hits += any(qrels[q].get(d) == 2 for d in first)
            judged += sum(d in qrels[q] for d in first)
        report.append(f"| {name} | {numbers(avg)} | {hits}/{len(run)} | {judged}/{10*len(run)} |")

    report += [
        "",
        "## Разница nDCG@10",
        "",
        "В скобках указан 95%-й интервал парного бутстрэпа. В каждой из 10 000 "
        "повторных выборок брали 25 запросов с возвращением, seed = 20260605.",
        "Интервал отражает разброс по запросам. Ошибки разметки и неполноту пула он не учитывает.",
        "",
    ]
    for name, base in [("Dense", "BM25"), ("Hybrid", "BM25"),
                       ("Hybrid + rerank", "Hybrid"), ("Hybrid + rerank", "BM25")]:
        report.append(f"- {name} относительно {base} — {compare(details[name], details[base])}.")
    report += [
        "",
        "## nDCG@10 по запросам",
        "",
        "| qid | BM25 | Dense | Hybrid | Hybrid + rerank |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for q in qrels:
        report.append(f"| {q} | {numbers(rows[q][0] for rows in details.values())} |")
    report += [
        "",
        "[Запросы](../queries/queries.tsv) · [Подбор параметров](fusion.md) · "
        "[Время поиска](latency.md) · [Разбор ошибок](../docs/error_analysis.md)",
    ]
    (ROOT / "results/neural.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report[:20]))


if __name__ == "__main__":
    main()

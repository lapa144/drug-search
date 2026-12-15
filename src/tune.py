from .eval_dense import ROOT, base_pool, base_scores, evaluate, numbers
from .fusion import convex, rrf
from .search import ranked


def main():
    scores = {q: (b, d) for q, b, d, _ in base_scores()}
    bm25 = {q: ranked(b) for q, (b, _) in scores.items()}
    dense = {q: ranked(d) for q, (_, d) in scores.items()}
    qrels = base_pool(bm25, dense)
    report = [
        "# Подбор параметров слияния",
        "",
        f"Подбирали и оценивали на одних и тех же {len(qrels)} запросах по nDCG@10.",
        "Отдельной тестовой выборки нет. Это сравнение внутри выборки.",
        f"Пул BM25 и dense содержит {sum(map(len, qrels.values()))} пар.",
        "Документ без оценки получает 0, поэтому новые результаты гибридов могут быть недооценены.",
        "Последний столбец показывает число таких пар в первых десятках.",
        "",
        "| Метод | Параметр | nDCG@10 | MAP | MRR | Без оценки |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    best = {}
    for method, grid in [("RRF", [1, 5, 10, 20, 40, 60, 100]),
                         ("Convex", [i / 10 for i in range(11)])]:
        for value in grid:
            rankings = {}
            for q, (b, d) in scores.items():
                if method == "RRF":
                    merged = rrf(bm25[q], dense[q], k=value)
                else:
                    merged = convex(b, d, alpha=value)
                rankings[q] = ranked(merged)
            avg, _ = evaluate(rankings, qrels)
            missing = sum(d not in qrels[q] for q, docs in rankings.items() for d in docs[:10])
            param = f"k={value}" if method == "RRF" else f"α={value:.1f}"
            report.append(f"| {method} | {param} | {numbers(avg)} | {missing} |")
            if method not in best or avg[0] > best[method][0]:
                best[method] = avg[0], param
    report.append("")
    for method, (ndcg, param) in best.items():
        report.append(f"- Лучшее значение для {method} при {param} — {ndcg:.4f}.")
    report += [
        "",
        "Для основного эксперимента заранее выбрали RRF с k=60. "
        "Сетка служит для проверки чувствительности к параметрам.",
    ]
    (ROOT / "results/fusion.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()

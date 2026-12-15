import argparse
from statistics import mean

import numpy as np

from .bm25 import bm25_scores
from .embed import SEED, read_queries
from .eval_dense import ROOT, load_qrels
from .facts import load_facts, supports
from .llm import MODEL, model_digest
from .metrics import ndcg_at_k
from .rag import RAG
from .rag_metrics import context_precision, context_recall, fact_coverage
from .pool import extend_pool
from .search import ranked


RAG_METRICS = ["Fact coverage", "Context precision", "Context recall"]
METRICS = ["nDCG@10"] + RAG_METRICS


def permutation_test(delta, n=10000):
    """Двусторонний парный тест: случайно меняем знак разницы по каждому запросу."""
    delta = np.asarray(delta, dtype=float)
    signs = np.random.default_rng(SEED).choice([-1, 1], size=(n, len(delta)))
    samples = np.abs((signs * delta).mean(axis=1))
    return (np.sum(samples >= abs(delta.mean()) - 1e-12) + 1) / (n + 1)


def bootstrap_ci(delta, n=10000):
    """95%-й интервал средней разницы, запросы берём с возвращением."""
    delta = np.asarray(delta, dtype=float)
    samples = np.random.default_rng(SEED).choice(delta, size=(n, len(delta)), replace=True)
    return np.percentile(samples.mean(axis=1), [2.5, 97.5])


def paired_test(rows, name, base):
    lines = [
        "| Метрика | Запросов | " + name + " | " + base + " | Разница | 95% CI | p |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for metric in METRICS:
        qids = [q for q, row in rows[name].items() if metric in row]
        a = [rows[name][q][metric] for q in qids]
        b = [rows[base][q][metric] for q in qids]
        delta = np.subtract(a, b)
        lo, hi = bootstrap_ci(delta)
        lines.append(
            f"| {metric} | {len(qids)} | {mean(a):.4f} | {mean(b):.4f} | {delta.mean():+.4f} "
            f"| [{lo:+.4f}, {hi:+.4f}] | {permutation_test(delta):.4f} |"
        )
    return lines


def get_runs(rag, queries):
    pipe = rag.pipe
    runs = {"BM25": {}, "Final": {}, "Final без реранкера": {}, "Final без HyDE": {}}
    for qid, query in queries.items():
        scores = bm25_scores(pipe.index, pipe.lengths, query, avgdl=pipe.avgdl)
        runs["BM25"][qid] = ranked(scores)
        runs["Final"][qid] = rag.retrieve(query)
        runs["Final без реранкера"][qid] = rag.retrieve(query, rerank=False)
        runs["Final без HyDE"][qid] = rag.retrieve(query, hyde=False)
    return runs


def evaluate(rag, runs, queries, qrels, facts):
    rows, answers = {}, {}
    for name, run in runs.items():
        rows[name], answers[name] = {}, {}
        for qid, query in queries.items():
            row = {"nDCG@10": ndcg_at_k(run[qid], qrels[qid], 10)}
            if qid in facts:
                result = rag.answer(query, run[qid])
                row["Fact coverage"] = fact_coverage(facts[qid], result["answer"])
                row["Context precision"] = context_precision(facts[qid], result["passages"])
                row["Context recall"] = context_recall(facts[qid], result["passages"])
                answers[name][qid] = result
            rows[name][qid] = row
    return rows, answers


def average(rows, metric):
    return mean(row[metric] for row in rows.values() if metric in row)


def write_answers(answers, facts, path):
    lines = [
        "# Ответы итоговой системы",
        "",
        f"Модель `{MODEL}`, temperature 0, seed {SEED}. Проект учебный, "
        "ответы нельзя использовать для решений о лечении.",
    ]
    for qid, result in answers.items():
        found = [f"{f['fact_id']}" for f in facts[qid] if supports(f["pattern"], result["answer"])]
        lines += [
            "",
            f"## q{qid}. {result['query']}",
            "",
            result["answer"],
            "",
            f"Факты в ответе: {', '.join(found) or 'нет'} из {len(facts[qid])}.",
            "",
        ]
        for i, p in enumerate(result["passages"], 1):
            lines.append(f"{i}. {p['name']} — `{p['doc_id']}` #{p['passage_id']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG and write results/rag.md")
    parser.add_argument("--extend-pool", action="store_true",
                        help="Append unjudged top-10 pairs to judging/pool.tsv")
    args = parser.parse_args()
    queries = read_queries()
    qrels = load_qrels()
    facts = load_facts()
    digest = model_digest()
    rag = RAG()
    runs = get_runs(rag, queries)
    # Обычный запуск не меняет разметку. Новые пары добавляем только по флагу.
    for name, run in runs.items():
        unjudged = sum(d not in qrels[q] for q in run for d in run[q][:10])
        if args.extend_pool:
            print(name, "new pairs:", extend_pool(run))
        elif unjudged:
            print(f"Warning: {name} has {unjudged} unjudged top-10 pairs. "
                  "Run with --extend-pool and label them in judging/qrels.tsv.")
    rows, answers = evaluate(rag, runs, queries, qrels, facts)

    report = [
        "# RAG на openFDA",
        "",
        f"Генератор `{MODEL}` (`{digest[:12]}`) в Ollama, temperature 0, seed {SEED}.",
        f"nDCG@10 считаем по {len(queries)} запросам и [общему пулу](../docs/judging.md). "
        f"Метрики RAG — по {len(facts)} запросам со [списком фактов](../judging/facts.tsv), "
        f"всего {sum(map(len, facts.values()))} фактов.",
        "В контекст попадают 5 фрагментов из первых 5 инструкций с разным текстом. "
        "Фрагменты во всех системах выбирает MiniLM по исходному запросу. "
        "Формулы в [README](../README.md).",
        "",
        "Final — BM25 и dense с HyDE, RRF с k=60 и MiniLM на первых 100 документах. "
        "В абляции без реранкера документы идут в порядке RRF, выбор фрагментов не меняется. "
        "Без HyDE dense получает исходный запрос, это поиск CP3.",
        "",
        "| Система | " + " | ".join(METRICS) + " | Оценено в топ-10 |",
        "| --- |" + " ---: |" * (len(METRICS) + 1),
    ]
    for name, run in runs.items():
        judged = sum(d in qrels[q] for q in run for d in run[q][:10])
        values = " | ".join(f"{average(rows[name], m):.4f}" for m in METRICS)
        report.append(f"| {name} | {values} | {judged}/{10 * len(run)} |")
    report += [
        "",
        "## По запросам",
        "",
        "Fact coverage для каждой системы.",
        "",
        "| qid | Фактов | " + " | ".join(runs) + " |",
        "| ---: | ---: |" + " ---: |" * len(runs),
    ]
    for qid in facts:
        values = " | ".join(f"{rows[name][qid]['Fact coverage']:.2f}" for name in runs)
        report.append(f"| {qid} | {len(facts[qid])} | {values} |")
    report += [
        "",
        "## Парный тест Final и BM25",
        "",
        "Сравниваем значения по одним и тем же запросам. p — двусторонний перестановочный тест: "
        "в каждой из 10 000 выборок случайно меняем знак разницы по каждому запросу. "
        "95%-й интервал — парный бутстрэп средней разницы, 10 000 выборок с возвращением. "
        f"Seed {SEED}. Поправку на множественные сравнения не делаем.",
        "",
        *paired_test(rows, "Final", "BM25"),
        "",
        "[Ответы итоговой системы](rag_answers.md)",
    ]
    (ROOT / "results/rag.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    write_answers(answers["Final"], facts, ROOT / "results/rag_answers.md")
    print("\n".join(report[:12 + len(runs)]))


if __name__ == "__main__":
    main()

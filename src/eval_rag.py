import argparse
from statistics import mean

import numpy as np

from .bm25 import bm25_scores
from .dense import dense_scores
from .embed import SEED, encode_queries, read_queries
from .eval_dense import ROOT, load_qrels
from .facts import load_facts, supports
from .fusion import rrf
from .llm import MODEL, model_digest
from .metrics import average_precision, ndcg_at_k, reciprocal_rank
from .rag import RAG
from .rag_metrics import context_precision, context_recall, fact_coverage
from .pool import extend_pool
from .rerank import TOP_N
from .search import ranked


RAG_METRICS = ["Fact coverage", "Context precision", "Context recall"]
METRICS = ["nDCG@10"] + RAG_METRICS
SEARCH_METRICS = ["nDCG@10", "MAP@100", "MRR"]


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


NAMES = ["BM25", "Dense", "Hybrid", "Hybrid + rerank", "Final без реранкера", "Final"]


def get_runs(rag, queries):
    """Все системы обрезаем до первых 100 документов, как у реранкера."""
    pipe = rag.pipe
    runs = {name: {} for name in NAMES}
    for qid, query in queries.items():
        bm25 = ranked(bm25_scores(pipe.index, pipe.lengths, query, avgdl=pipe.avgdl))
        dense = ranked(dense_scores(pipe.ids, pipe.vectors, encode_queries(pipe.encoder, [query])[0])[0])
        runs["BM25"][qid] = bm25[:TOP_N]
        runs["Dense"][qid] = dense[:TOP_N]
        runs["Hybrid"][qid] = ranked(rrf(bm25, dense))[:TOP_N]
        runs["Hybrid + rerank"][qid] = rag.retrieve(query, hyde=False)
        runs["Final без реранкера"][qid] = rag.retrieve(query, rerank=False)
        runs["Final"][qid] = rag.retrieve(query)
    return runs


def evaluate(rag, runs, queries, qrels, facts):
    rows, answers = {}, {}
    for name, run in runs.items():
        rows[name], answers[name] = {}, {}
        for qid, query in queries.items():
            row = {
                "nDCG@10": ndcg_at_k(run[qid], qrels[qid], 10),
                "MAP@100": average_precision(run[qid], qrels[qid]),
                "MRR": reciprocal_rank(run[qid], qrels[qid]),
                "Полный ответ": float(any(qrels[qid].get(d) == 2 for d in run[qid][:10])),
            }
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
        "Dense — bi-encoder BGE по фрагментам, Hybrid — RRF BM25 и dense с k=60, "
        "Hybrid + rerank — MiniLM на первых 100 документах Hybrid, это итоговая система CP3. "
        "Final добавляет HyDE: dense ищет по вектору запроса и гипотетического фрагмента. "
        "Final без реранкера — абляция, где документы идут в порядке RRF. "
        "Hybrid + rerank одновременно служит абляцией Final без HyDE.",
        "",
        "## Сводная таблица",
        "",
        "Выдачу всех систем обрезаем до 100 документов, поэтому MAP@100 немного ниже MAP "
        "по полной выдаче в [neural.md](neural.md). Полный ответ — хотя бы одна оценка 2 "
        "в первой десятке.",
        "",
        "| Система | " + " | ".join(SEARCH_METRICS) + " | Полный ответ | "
        + " | ".join(RAG_METRICS) + " | Оценено в топ-10 |",
        "| --- |" + " ---: |" * (len(SEARCH_METRICS) + len(RAG_METRICS) + 2),
    ]
    for name, run in runs.items():
        judged = sum(d in qrels[q] for q in run for d in run[q][:10])
        hits = sum(row["Полный ответ"] for row in rows[name].values())
        search = " | ".join(f"{average(rows[name], m):.4f}" for m in SEARCH_METRICS)
        answer = " | ".join(f"{average(rows[name], m):.4f}" for m in RAG_METRICS)
        report.append(f"| {name} | {search} | {hits:.0f}/{len(run)} | {answer} | {judged}/{10 * len(run)} |")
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
        "## Парные тесты",
        "",
        "Сравниваем значения по одним и тем же запросам. p — двусторонний перестановочный тест: "
        "в каждой из 10 000 выборок случайно меняем знак разницы по каждому запросу. "
        "95%-й интервал — парный бутстрэп средней разницы, 10 000 выборок с возвращением. "
        f"Seed {SEED}. Поправку на множественные сравнения не делаем.",
        "",
        "### Final и BM25",
        "",
        *paired_test(rows, "Final", "BM25"),
        "",
        "### Final и Hybrid",
        "",
        *paired_test(rows, "Final", "Hybrid"),
        "",
        "[Ответы итоговой системы](rag_answers.md)",
    ]
    (ROOT / "results/rag.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    write_answers(answers["Final"], facts, ROOT / "results/rag_answers.md")
    print("\n".join(report[:16 + len(runs)]))


if __name__ == "__main__":
    main()

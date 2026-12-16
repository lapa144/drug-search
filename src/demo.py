import argparse

from .bm25 import bm25_scores
from .embed import read_queries
from .eval_dense import load_qrels
from .facts import load_facts, supports
from .metrics import ndcg_at_k
from .rag import RAG
from .search import ranked


def show_ranking(title, ranking, rels, corpus, k=5):
    print(f"\n{title}: nDCG@10 = {ndcg_at_k(ranking, rels, 10):.4f}")
    for i, doc_id in enumerate(ranking[:k], 1):
        rel = rels.get(doc_id, "-")
        print(f"  {i}. rel={rel}  {corpus[doc_id]['display_name']}")


def main():
    parser = argparse.ArgumentParser(description="Show BM25, Final and the RAG answer for test queries")
    parser.add_argument("qids", nargs="+", help="Query ids from queries/queries.tsv")
    args = parser.parse_args()
    queries, qrels, facts = read_queries(), load_qrels(), load_facts()
    rag = RAG()
    pipe = rag.pipe
    for qid in args.qids:
        query = queries[qid]
        print("=" * 80)
        print(f"q{qid}. {query}")
        bm25 = ranked(bm25_scores(pipe.index, pipe.lengths, query, avgdl=pipe.avgdl))
        show_ranking("BM25", bm25, qrels[qid], rag.corpus)
        final = rag.retrieve(query)
        show_ranking("Final (HyDE + RRF + MiniLM)", final, qrels[qid], rag.corpus)
        result = rag.answer(query, final)
        print("\nОтвет:\n" + result["answer"] + "\n")
        for i, p in enumerate(result["passages"], 1):
            print(f"  [{i}] {p['name']} #{p['passage_id']}")
        if qid in facts:
            found = [f for f in facts[qid] if supports(f["pattern"], result["answer"])]
            print(f"\nФакты в ответе: {len(found)} из {len(facts[qid])}")
            for f in facts[qid]:
                print(f"  {'+' if f in found else '-'} {f['fact']}")
        else:
            print("\nДля этого запроса списка фактов нет, мало инструкций с оценкой 2.")
    print("\nУчебный проект, ответы нельзя использовать для решений о лечении.")


if __name__ == "__main__":
    main()

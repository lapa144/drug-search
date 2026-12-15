import argparse

from .hyde import hyde_passage, hyde_vector
from .llm import LLM
from .passages import doc_passages, load_corpus
from .rerank import TOP_N, rerank


CONTEXT_PASSAGES = 5
SYSTEM = (
    "You answer patients' questions about medicines using only the numbered passages "
    "from US drug labels. Do not add facts that are not in the passages. "
    "This is an educational project, so do not give personal medical advice."
)
PROMPT = """Passages:
{context}

Question: {query}

Answer in 2-5 sentences using only the passages. Cite the passages you use in square brackets, for example [1]. If the passages do not answer the question, say that the labels found do not answer it."""


def select_passages(model, query, passages, k=CONTEXT_PASSAGES):
    """Сортируем фрагменты cross-encoder'ом по исходному запросу."""
    texts = {i: f"{p['name']}\n{p['text']}" for i, p in enumerate(passages)}
    return [passages[i] for i, _ in rerank(model, query, texts)[:k]]


def format_context(passages):
    return "\n\n".join(f"[{i}] {p['name']}: {p['text']}" for i, p in enumerate(passages, 1))


class RAG:
    def __init__(self, pipeline=None, llm=None):
        if pipeline is None:
            from .pipeline import Pipeline

            pipeline = Pipeline()
        self.pipe = pipeline
        self.llm = llm or LLM()
        self.corpus = load_corpus()

    def retrieve(self, query, hyde=True, rerank=True):
        vector = None
        if hyde:
            passage = hyde_passage(self.llm, query)
            vector = hyde_vector(self.pipe.encoder, query, passage)
        return [hit["doc_id"] for hit in self.pipe.search(query, k=TOP_N, vector=vector, rerank=rerank)]

    def answer(self, query, ranking=None):
        if ranking is None:
            ranking = self.retrieve(query)
        passages = select_passages(self.pipe.reranker, query, doc_passages(ranking, self.corpus))
        prompt = PROMPT.format(context=format_context(passages), query=query)
        return {
            "query": query,
            "answer": self.llm.chat(SYSTEM, prompt),
            "passages": passages,
            "ranking": ranking,
        }


def main():
    parser = argparse.ArgumentParser(description="Answer a question from openFDA labels")
    parser.add_argument("query", help="Question in quotes")
    parser.add_argument("--no-hyde", action="store_true", help="Search with the original query only")
    args = parser.parse_args()
    if not args.query.strip():
        raise SystemExit("Empty query")
    rag = RAG()
    result = rag.answer(args.query, rag.retrieve(args.query, hyde=not args.no_hyde))
    print(result["answer"])
    print()
    for i, p in enumerate(result["passages"], 1):
        print(f"[{i}] {p['doc_id']} #{p['passage_id']}  {p['name']}")
    print("\nEducational project. Not medical advice.")


if __name__ == "__main__":
    main()

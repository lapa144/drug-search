import argparse
import json
import re

from .parse import CORPUS_PATH


PASSAGE_WORDS = 100
CONTEXT_DOCS = 5
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_passages(text, size=PASSAGE_WORDS):
    """Собираем целые предложения, пока фрагмент не превысит size слов."""
    passages, current = [], []
    for sentence in SENTENCE_END.split(text):
        words = sentence.split()
        if current and len(current) + len(words) > size:
            passages.append(" ".join(current))
            current = []
        current += words
        # Слишком длинное предложение режем по size слов.
        while len(current) > size:
            passages.append(" ".join(current[:size]))
            current = current[size:]
    if current:
        passages.append(" ".join(current))
    return passages


def load_corpus():
    with CORPUS_PATH.open(encoding="utf-8") as f:
        return {doc["set_id"]: doc for doc in map(json.loads, f)}


def doc_passages(ranking, corpus, n_docs=CONTEXT_DOCS):
    """Фрагменты первых n_docs инструкций с разным текстом, без повторов фрагментов."""
    seen, seen_passages, passages = set(), set(), []
    for doc_id in ranking:
        doc = corpus[doc_id]
        if doc["text"] in seen:
            continue
        seen.add(doc["text"])
        for passage_id, text in enumerate(split_passages(doc["text"])):
            # Разные инструкции часто содержат одинаковые абзацы.
            if text in seen_passages:
                continue
            seen_passages.add(text)
            passages.append({
                "doc_id": doc_id,
                "passage_id": passage_id,
                "name": doc["display_name"],
                "text": text,
            })
        if len(seen) == n_docs:
            break
    return passages


def main():
    from .pipeline import Pipeline

    parser = argparse.ArgumentParser(description="Split top documents into RAG passages")
    parser.add_argument("query", help="Search query in quotes")
    args = parser.parse_args()
    ranking = [hit["doc_id"] for hit in Pipeline().search(args.query, k=20)]
    passages = doc_passages(ranking, load_corpus())
    for p in passages:
        print(f"{p['doc_id'][:13]}  {p['passage_id']:3}  {len(p['text'].split()):3}  {p['name']}")
    print("Passages:", len(passages))


if __name__ == "__main__":
    main()

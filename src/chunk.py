import json

if __package__:
    from .parse import CORPUS_PATH
else:
    from parse import CORPUS_PATH


CHUNKS_PATH = CORPUS_PATH.with_name("chunks.jsonl")
CHUNK_SIZE = 200
OVERLAP = 50


def iter_chunks(doc):
    """Нумеруем фрагменты с нуля внутри каждой инструкции."""
    words = doc["text"].split()
    step = CHUNK_SIZE - OVERLAP
    for chunk_id, start in enumerate(range(0, len(words), step)):
        end = start + CHUNK_SIZE
        text = " ".join(words[start:end])
        yield {
            "doc_id": doc["set_id"],
            "chunk_id": chunk_id,
            "text": f"{doc['display_name']}\n{text}",
        }
        # Не создаём последний фрагмент только из перекрытия.
        if end >= len(words):
            break


def main():
    total = 0
    tmp = CHUNKS_PATH.with_suffix(".jsonl.part")
    with CORPUS_PATH.open(encoding="utf-8") as src, tmp.open("w", encoding="utf-8") as out:
        for line in src:
            for chunk in iter_chunks(json.loads(line)):
                out.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                total += 1
    tmp.replace(CHUNKS_PATH)
    print("Chunks:", total)


if __name__ == "__main__":
    main()

import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from .tokenizer import tokenize
else:
    from tokenizer import tokenize


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def build_index(docs):
    index = defaultdict(list)
    lengths = {}
    for doc in docs:
        doc_id = doc["set_id"]
        tokens = tokenize(doc["display_name"])
        generic = tokenize(doc["generic_name"])
        if generic != tokens:
            tokens.extend(generic)
        tokens.extend(tokenize(doc["text"]))

        lengths[doc_id] = len(tokens)
        for term, tf in Counter(tokens).items():
            index[term].append((doc_id, tf))

    return dict(index), lengths


def load_index():
    with (DATA_DIR / "index.pkl").open("rb") as f:
        data = pickle.load(f)
    lengths = data["lengths"]
    avgdl = sum(lengths.values()) / len(lengths) if lengths else 0
    return data["index"], lengths, avgdl


if __name__ == "__main__":
    with (DATA_DIR / "corpus.jsonl").open(encoding="utf-8") as f:
        index, lengths = build_index(json.loads(line) for line in f)

    with (DATA_DIR / "index.pkl").open("wb") as f:
        pickle.dump({"index": index, "lengths": lengths}, f)

    print("Documents:", len(lengths))
    print("Vocabulary:", len(index))
    print("Postings:", sum(len(postings) for postings in index.values()))

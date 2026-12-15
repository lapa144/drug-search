import csv
import json

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from .chunk import CHUNKS_PATH
from .index import DATA_DIR


MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
QUERIES_PATH = DATA_DIR.parent / "queries/queries.tsv"
SEED = 20260605


def read_queries():
    with QUERIES_PATH.open(encoding="utf-8") as f:
        return {r["qid"]: r["text"] for r in csv.DictReader(f, delimiter="\t")}


def load_encoder():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    return SentenceTransformer(MODEL, revision=REVISION)


def encode_queries(model, queries):
    texts = [QUERY_PREFIX + q for q in queries]
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


def encode_chunks(model, chunks):
    ids = []
    unique = {}
    rows = []
    for chunk in chunks:
        ids.append([chunk["doc_id"], chunk["chunk_id"]])
        # Один вектор на одинаковый текст, но сохраняем все идентификаторы.
        rows.append(unique.setdefault(chunk["text"], len(unique)))
    vectors = model.encode(list(unique), batch_size=32, normalize_embeddings=True)
    return ids, vectors[rows]


def main():
    model = load_encoder()
    queries = read_queries()
    query_emb = encode_queries(model, queries.values())
    with CHUNKS_PATH.open(encoding="utf-8") as f:
        ids, chunk_emb = encode_chunks(model, map(json.loads, f))
    for name, vectors in [("Queries", query_emb), ("Chunks", chunk_emb)]:
        norms = np.linalg.norm(vectors, axis=1)
        print(name, vectors.shape, f"norms: {norms.min():.6f}..{norms.max():.6f}")


if __name__ == "__main__":
    main()

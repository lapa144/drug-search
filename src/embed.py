import csv
import hashlib
import json
import os

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from .chunk import CHUNKS_PATH
from .index import DATA_DIR


MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
QUERIES_PATH = DATA_DIR.parent / "queries/queries.tsv"
SEED = int(os.environ.get("SEED", 20260605))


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
    vectors = model.encode(
        list(unique), batch_size=32, normalize_embeddings=True, show_progress_bar=True
    )
    return ids, vectors[rows]


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def embeddings(kind, model=None):
    """Проверяем содержимое входа, чтобы пересборка корпуса не портила кэш."""
    source = {"chunk": CHUNKS_PATH, "query": QUERIES_PATH}[kind]
    matrix = DATA_DIR / f"{kind}_emb.npy"
    mapping = DATA_DIR / f"{kind}_ids.json"
    meta = DATA_DIR / f"{kind}_meta.json"
    key = [MODEL, REVISION, QUERY_PREFIX if kind == "query" else "", sha256(source)]
    if matrix.exists() and mapping.exists() and meta.exists():
        expected = json.dumps(key + [sha256(matrix), sha256(mapping)])
        if meta.read_text(encoding="utf-8") == expected:
            return json.loads(mapping.read_text(encoding="utf-8")), np.load(matrix)

    if model is None:
        model = load_encoder()
    if kind == "query":
        queries = read_queries()
        ids = list(queries)
        vectors = encode_queries(model, queries.values())
    else:
        with source.open(encoding="utf-8") as f:
            ids, vectors = encode_chunks(model, map(json.loads, f))

    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        raise ValueError(f"Invalid {kind} embeddings")
    np.save(matrix, vectors)
    mapping.write_text(json.dumps(ids), encoding="utf-8")
    meta.write_text(json.dumps(key + [sha256(matrix), sha256(mapping)]), encoding="utf-8")
    return ids, vectors


def main():
    for kind in ("query", "chunk"):
        ids, vectors = embeddings(kind)
        print(kind, len(ids), vectors.shape, vectors.dtype)


if __name__ == "__main__":
    main()

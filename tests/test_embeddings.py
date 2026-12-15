import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from src import embed
from src.chunk import iter_chunks


class EmbeddingTest(unittest.TestCase):
    def test_windows(self):
        for size in (1, 200, 201, 350, 351):
            words = list(map(str, range(size)))
            doc = {"set_id": "d", "display_name": "Name", "text": " ".join(words)}
            chunks = list(iter_chunks(doc))
            self.assertEqual(len(chunks), 1 + (max(size - 200, 0) + 149) // 150)
            for i, chunk in enumerate(chunks):
                self.assertEqual((chunk["doc_id"], chunk["chunk_id"]), ("d", i))
                expected = " ".join(words[150 * i:150 * i + 200])
                self.assertEqual(chunk["text"], "Name\n" + expected)

    def test_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "chunks.jsonl"
            rows = [{"doc_id": d, "chunk_id": 0, "text": "same"} for d in ("a", "b")]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            model = Mock()
            model.encode.return_value = np.array([[1., 0.]])

            with patch.multiple(embed, DATA_DIR=directory, CHUNKS_PATH=path):
                ids, vectors = embed.embeddings("chunk", model)
                self.assertEqual(ids, [["a", 0], ["b", 0]])
                self.assertEqual(model.encode.call_args.args[0], ["same"])
                np.testing.assert_array_equal(vectors[0], vectors[1])
                embed.embeddings("chunk", model)
                self.assertEqual(model.encode.call_count, 1)
                path.write_text(path.read_text().replace("same", "other"))
                embed.embeddings("chunk", model)
                self.assertEqual(model.encode.call_count, 2)
                (directory / "chunk_emb.npy").write_bytes(b"broken")
                embed.embeddings("chunk", model)
                self.assertEqual(model.encode.call_count, 3)

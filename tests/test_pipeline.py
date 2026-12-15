import unittest
from unittest.mock import Mock

import numpy as np

from src.pipeline import Pipeline


class PipelineTest(unittest.TestCase):
    def test_return_the_scored_passage(self):
        # Два документа, у первого лучший фрагмент не в начале.
        pipe = Pipeline.__new__(Pipeline)
        pipe.index = {"test": [("b", 1)]}
        pipe.lengths = {"a": 2, "b": 2}
        pipe.avgdl = 2
        pipe.ids = [["a", 0], ["a", 1], ["b", 0]]
        pipe.texts = ["A\nfirst", "A\nsecond", "B\nthird"]
        pipe.vectors = np.array([[0, -1], [1, 0], [0, 1]])
        pipe.encoder = Mock()
        pipe.encoder.encode.return_value = np.array([[1, 0]])
        pipe.reranker = Mock()
        pipe.reranker.predict.side_effect = lambda pairs, **kw: [
            float(text == "A\nsecond") for _, text in pairs
        ]
        self.assertEqual(pipe.search("test", 1), [{
            "doc_id": "a", "chunk_id": 1, "text": "A\nsecond",
            "display_name": "A", "score": 1.0,
        }])
        self.assertEqual(pipe.search(" "), [])
        with self.assertRaises(ValueError):
            pipe.search("test", 101)

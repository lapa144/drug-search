import unittest
from unittest.mock import Mock

import numpy as np

from src.dense import dense_scores
from src.fusion import convex, min_max, rrf
from src.rerank import rerank
from src.search import top_k


class SearchTest(unittest.TestCase):
    def test_best_chunk_and_ties(self):
        ids = [["b", 0], ["a", 0], ["b", 1], ["c", 0], ["b", 2]]
        chunks = np.array([[0, 1], [1, 0], [1, 0], [-1, 0], [1, 0]])
        scores, best = dense_scores(ids, chunks, np.array([1, 0]))
        self.assertEqual(scores, {"b": 1, "a": 1, "c": -1})
        self.assertEqual(best, {"b": 2, "a": 1, "c": 3})
        self.assertEqual(top_k(scores, 2), [("a", 1), ("b", 1)])

    def test_rrf(self):
        scores = rrf(["a", "b"], ["b", "c"])
        self.assertAlmostEqual(scores["a"], 1 / 61)
        self.assertAlmostEqual(scores["b"], 1 / 62 + 1 / 61)
        self.assertAlmostEqual(scores["c"], 1 / 62)
        self.assertEqual(rrf([], ["b"], k=5), {"b": 1 / 6})

    def test_convex(self):
        self.assertEqual(min_max({"a": 5, "b": 5}), {"a": 0, "b": 0})
        b, d = {"a": 2, "b": 1}, {"a": -1, "b": 0, "c": 1}
        self.assertEqual(convex(b, d, 0.25), {"a": 0.25, "b": 0.5, "c": 0.75})
        self.assertEqual(convex(b, d, 1), min_max(b))
        self.assertEqual(convex(b, d, 0), min_max(d))
        with self.assertRaises(ValueError):
            convex(b, d, -1)

    def test_rerank(self):
        model = Mock()
        model.predict.return_value = np.array([0.3, 0.9, 0.9])
        passages = {"a": "x", "c": "y", "b": "z"}
        results = rerank(model, "q", passages, batch_size=2)
        self.assertEqual([d for d, _ in results], ["b", "c", "a"])
        model.predict.assert_called_once_with(
            [("q", "x"), ("q", "y"), ("q", "z")], batch_size=2, show_progress_bar=False
        )
        self.assertEqual(rerank(model, "q", {}), [])

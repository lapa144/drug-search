import unittest

import numpy as np

from src.dense import dense_scores
from src.search import top_k


class SearchTest(unittest.TestCase):
    def test_best_chunk_and_ties(self):
        ids = [["b", 0], ["a", 0], ["b", 1], ["c", 0], ["b", 2]]
        chunks = np.array([[0, 1], [1, 0], [1, 0], [-1, 0], [1, 0]])
        scores, best = dense_scores(ids, chunks, np.array([1, 0]))
        self.assertEqual(scores, {"b": 1, "a": 1, "c": -1})
        self.assertEqual(best, {"b": 2, "a": 1, "c": 3})
        self.assertEqual(top_k(scores, 2), [("a", 1), ("b", 1)])

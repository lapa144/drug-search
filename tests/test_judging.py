import csv
import unittest

from src.eval_dense import ROOT, load_qrels


class JudgingTest(unittest.TestCase):
    def test_pool_and_labels_match(self):
        with (ROOT / "judging/pool.tsv").open(encoding="utf-8") as f:
            pairs = [(r["qid"], r["doc_id"]) for r in csv.DictReader(f, delimiter="\t")]
        self.assertEqual(len(set(pairs)), len(pairs))
        qrels = load_qrels()
        self.assertEqual(len(qrels), 25)
        self.assertEqual(set(pairs), {(q, d) for q, rels in qrels.items() for d in rels})
        self.assertTrue(all(len(rels) >= 10 for rels in qrels.values()))

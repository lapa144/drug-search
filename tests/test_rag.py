import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from src.eval_rag import bootstrap_ci, permutation_test
from src.facts import supports
from src.hyde import hyde_vector
from src.llm import LLM
from src.passages import doc_passages, split_passages
from src.pipeline import Pipeline
from src.rag import RAG
from src.rag_metrics import context_precision, context_recall, fact_coverage


class PassageTest(unittest.TestCase):
    def test_split_keeps_sentences(self):
        text = "One two three. Four five. Six seven eight nine."
        self.assertEqual(split_passages(text, size=4), ["One two three.", "Four five.", "Six seven eight nine."])
        self.assertEqual(split_passages(text, size=5), ["One two three. Four five.", "Six seven eight nine."])
        long = " ".join(map(str, range(12))) + "."
        self.assertEqual([len(p.split()) for p in split_passages(long, size=5)], [5, 5, 2])
        self.assertEqual(" ".join(split_passages(long, size=5)), long)
        self.assertEqual(split_passages(""), [])

    def test_skip_duplicate_texts(self):
        corpus = {
            "a": {"display_name": "A", "text": "Same text. More."},
            "b": {"display_name": "B", "text": "Same text. More."},
            "c": {"display_name": "C", "text": "Other text."},
        }
        passages = doc_passages(["a", "b", "c"], corpus, n_docs=2)
        self.assertEqual([(p["doc_id"], p["passage_id"]) for p in passages], [("a", 0), ("c", 0)])
        self.assertEqual(passages[0]["text"], "Same text. More.")
        corpus["d"] = {"display_name": "D", "text": "Other text. New one."}
        passages = doc_passages(["c", "d"], corpus, n_docs=2)
        self.assertEqual([p["text"] for p in passages], ["Other text.", "Other text. New one."])
        passages = [p["text"] for p in doc_passages(["c", "d"], {
            "c": {"display_name": "C", "text": "x " * 99 + "end."},
            "d": {"display_name": "D", "text": "x " * 99 + "end. Tail."},
        }, n_docs=2)]
        self.assertEqual(passages, ["x " * 99 + "end.", "Tail."])


class GenerationTest(unittest.TestCase):
    def test_llm_cache(self):
        with tempfile.TemporaryDirectory() as tmp, patch("src.llm.requests.post") as post:
            post.return_value.json.return_value = {"message": {"content": " Answer [1]. "}}
            path = Path(tmp) / "cache.jsonl"
            self.assertEqual(LLM(cache_path=path).chat("sys", "q"), "Answer [1].")
            self.assertEqual(LLM(cache_path=path).chat("sys", "q"), "Answer [1].")
            post.assert_called_once()
            options = post.call_args.kwargs["json"]["options"]
            self.assertEqual((options["temperature"], options["seed"]), (0, 20260605))

    def test_answer_uses_best_passages(self):
        rag = RAG.__new__(RAG)
        rag.corpus = {
            "a": {"display_name": "A", "text": "Take with food. Store cold."},
            "b": {"display_name": "B", "text": "Do not drive."},
        }
        rag.pipe = Mock()
        rag.pipe.reranker.predict.side_effect = lambda pairs, **kw: [
            float("drive" in text) for _, text in pairs
        ]
        rag.llm = Mock()
        rag.llm.chat.return_value = "Do not drive [1]."
        result = rag.answer("Can I drive?", ranking=["a", "b"])
        self.assertEqual(result["answer"], "Do not drive [1].")
        self.assertEqual(result["passages"][0]["doc_id"], "b")
        prompt = rag.llm.chat.call_args.args[1]
        self.assertIn("[1] B: Do not drive.", prompt)
        self.assertIn("Question: Can I drive?", prompt)


class HydeTest(unittest.TestCase):
    def test_vector_is_normalized_sum(self):
        encoder = Mock()
        encoder.encode.side_effect = [np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])]
        vector = hyde_vector(encoder, "q", "passage")
        np.testing.assert_allclose(vector, [2 ** -0.5, 2 ** -0.5])
        self.assertEqual(encoder.encode.call_args_list[1].args[0], ["passage"])

    def test_pipeline_uses_given_vector(self):
        pipe = Pipeline.__new__(Pipeline)
        pipe.index, pipe.lengths, pipe.avgdl = {}, {"a": 1, "b": 1}, 1
        pipe.ids = [["a", 0], ["b", 0]]
        pipe.texts = ["A\nx", "B\ny"]
        pipe.vectors = np.array([[1, 0], [0, 1]])
        pipe.encoder = Mock()
        pipe.reranker = Mock()
        pipe.reranker.predict.side_effect = lambda pairs, **kw: [-float(i) for i in range(len(pairs))]
        hits = pipe.search("q", 1, vector=np.array([0, 1]))
        pipe.encoder.encode.assert_not_called()
        self.assertEqual(hits[0]["doc_id"], "b")


class FactTest(unittest.TestCase):
    def test_supports(self):
        self.assertTrue(supports("dizz", "It may cause Dizziness."))
        self.assertFalse(supports("ck", "check the label"))
        self.assertTrue(supports("bleed;warfarin|anticoagul", "bleeding with anticoagulants"))
        self.assertFalse(supports("bleed;warfarin|anticoagul", "bleeding risk"))
        self.assertTrue(supports("6 to 8|6-8", "every 6-8 hours"))
        self.assertTrue(supports("below 30|<30|< 30", "eGFR <30 mL/min"))
        self.assertTrue(supports("<30", "(<30 mL/min)"))
        self.assertFalse(supports("30", "eGFR 130"))

    def test_fact_coverage(self):
        facts = [{"pattern": "dizz"}, {"pattern": "somnolen|drows"}, {"pattern": "ataxia"}]
        self.assertAlmostEqual(fact_coverage(facts, "It can cause dizziness and drowsiness."), 2 / 3)
        self.assertEqual(fact_coverage(facts, ""), 0)

    def test_context_precision_recall(self):
        facts = [{"pattern": "dizz"}, {"pattern": "ataxia"}, {"pattern": "edema"}]
        passages = [{"text": "nausea"}, {"text": "dizziness"}, {"text": "ataxia and dizziness"}]
        self.assertAlmostEqual(context_recall(facts, passages), 2 / 3)
        self.assertAlmostEqual(context_precision(facts, passages), (1 / 2 + 2 / 3) / 2)
        self.assertEqual(context_precision(facts, passages[:1]), 0)

    def test_pipeline_without_reranker(self):
        pipe = Pipeline.__new__(Pipeline)
        pipe.index, pipe.lengths, pipe.avgdl = {"x": [("a", 1)]}, {"a": 1, "b": 1}, 1
        pipe.ids = [["a", 0], ["b", 0]]
        pipe.texts = ["A\nx", "B\ny"]
        pipe.vectors = np.array([[1, 0], [0, 1]])
        pipe.encoder = Mock()
        pipe.encoder.encode.return_value = np.array([[1, 0]])
        pipe.reranker = Mock()
        hits = pipe.search("x", 2, rerank=False)
        pipe.reranker.predict.assert_not_called()
        self.assertEqual([h["doc_id"] for h in hits], ["a", "b"])
        self.assertAlmostEqual(hits[0]["score"], 2 / 61)


class PairedTest(unittest.TestCase):
    def test_permutation(self):
        self.assertEqual(permutation_test([0, 0, 0]), 1)
        # Из 8 вариантов знаков только два дают |среднее| = 1.
        self.assertAlmostEqual(permutation_test([1, 1, 1]), 0.25, delta=0.02)
        self.assertLess(permutation_test([0.5] * 20), 0.001)

    def test_bootstrap(self):
        lo, hi = bootstrap_ci([0.2] * 10)
        self.assertAlmostEqual(lo, 0.2)
        self.assertAlmostEqual(hi, 0.2)
        lo, hi = bootstrap_ci([0, 1] * 10)
        self.assertTrue(lo < 0.5 < hi)

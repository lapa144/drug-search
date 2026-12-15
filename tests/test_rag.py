import unittest

from src.passages import doc_passages, split_passages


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

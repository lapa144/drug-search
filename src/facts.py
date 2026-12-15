import csv
import re

from .eval_dense import ROOT, load_qrels
from .passages import load_corpus


FACTS_PATH = ROOT / "judging/facts.tsv"


def load_facts():
    facts = {}
    with FACTS_PATH.open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            facts.setdefault(r["qid"], []).append(r)
    return facts


def supports(pattern, text):
    """Группы через ';' обязательны, внутри группы хватает одного варианта через '|'.

    Вариант ищем без учёта регистра с начала слова: 'dizz' находит 'dizziness'.
    Перед вариантом не должно быть буквы или цифры, так работают и варианты вроде '<30'.
    """
    return all(
        any(re.search(r"(?<!\w)" + re.escape(alt.strip()), text, re.IGNORECASE) for alt in group.split("|"))
        for group in pattern.split(";")
    )


def main():
    facts = load_facts()
    qrels = load_qrels()
    corpus = load_corpus()
    print("Queries:", len(facts), "Facts:", sum(map(len, facts.values())))
    for qid, rows in facts.items():
        full = [corpus[d]["text"] for d, rel in qrels[qid].items() if rel == 2]
        counts = [sum(supports(r["pattern"], t) for t in full) for r in rows]
        print(f"q{qid:>2}  rel=2 docs {len(full):2}  supported by", counts)
        if 0 in counts:
            raise ValueError(f"Fact without support in rel=2 documents: q{qid}")


if __name__ == "__main__":
    main()

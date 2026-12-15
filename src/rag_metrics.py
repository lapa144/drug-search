from .facts import supports
from .metrics import average_precision


def fact_coverage(facts, answer):
    """Доля фактов запроса, которые есть в ответе модели."""
    return sum(supports(f["pattern"], answer) for f in facts) / len(facts)


def relevant_passages(facts, passages):
    return [any(supports(f["pattern"], p["text"]) for f in facts) for p in passages]


def context_recall(facts, passages):
    """Доля фактов, которые подтверждает хотя бы один фрагмент контекста."""
    return sum(any(supports(f["pattern"], p["text"]) for p in passages) for f in facts) / len(facts)


def context_precision(facts, passages):
    """Среднее Precision@i по позициям фрагментов хотя бы с одним фактом."""
    rels = dict(enumerate(map(int, relevant_passages(facts, passages))))
    return average_precision(list(rels), rels)

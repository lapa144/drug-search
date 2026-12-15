from .facts import supports


def fact_coverage(facts, answer):
    """Доля фактов запроса, которые есть в ответе модели."""
    return sum(supports(f["pattern"], answer) for f in facts) / len(facts)

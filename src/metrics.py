import math


def dcg(rels_list):
    return sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rels_list))


def ndcg_at_k(ranking, rels, k=10):
    actual = [rels.get(d, 0) for d in ranking[:k]]
    ideal = sorted(rels.values(), reverse=True)[:k]
    idcg = dcg(ideal)
    if idcg == 0:
        return 0.0
    return dcg(actual) / idcg


def reciprocal_rank(ranking, rels):
    for i, doc_id in enumerate(ranking, start=1):
        if rels.get(doc_id, 0) >= 1:
            return 1.0 / i
    return 0.0


def average_precision(ranking, rels):
    relevant_total = sum(1 for rel in rels.values() if rel >= 1)
    if relevant_total == 0:
        return 0.0

    hits = 0
    precision_sum = 0.0
    for i, doc_id in enumerate(ranking, start=1):
        if rels.get(doc_id, 0) >= 1:
            hits += 1
            precision_sum += hits / i
    return precision_sum / relevant_total


def mean_average_precision(rankings, qrels):
    if not qrels:
        return 0.0
    values = [average_precision(rankings.get(q, []), rels) for q, rels in qrels.items()]
    return sum(values) / len(values)


def mean_reciprocal_rank(rankings, qrels):
    if not qrels:
        return 0.0
    values = [reciprocal_rank(rankings.get(q, []), rels) for q, rels in qrels.items()]
    return sum(values) / len(values)


if __name__ == "__main__":
    rankings = {"q1": ["a", "b", "c"], "q2": ["b", "a"]}
    qrels = {"q1": {"a": 0, "b": 1, "c": 2}, "q2": {"a": 0, "b": 2}}
    ndcg = ndcg_at_k(rankings["q1"], qrels["q1"])
    ap = average_precision(rankings["q1"], qrels["q1"])
    map_score = mean_average_precision(rankings, qrels)
    mrr = mean_reciprocal_rank(rankings, qrels)

    assert math.isclose(ndcg, (1 / math.log2(3) + 3 / 2) / (3 + 1 / math.log2(3)))
    assert math.isclose(ap, (1 / 2 + 2 / 3) / 2)
    assert math.isclose(map_score, 19 / 24)
    assert math.isclose(mrr, 3 / 4)
    print(f"q1: nDCG@10 = {ndcg:.4f}, AP = {ap:.4f}")
    print(f"MAP = {map_score:.4f}, MRR = {mrr:.4f}")

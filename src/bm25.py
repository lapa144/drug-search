import math
from collections import defaultdict

if __package__:
    from .tokenizer import tokenize
else:
    from tokenizer import tokenize


def bm25_scores(index, lengths, query, k1=1.2, b=0.75, *, avgdl=None):
    """Возвращает оценки BM25 для документов с термами запроса.

    avgdl = sum(lengths.values()) / N
    idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
    K(d) = k1 * (1 - b + b * lengths[d] / avgdl)
    BM25(d, q) = sum(idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + K(d)) for t in q)
    """
    N = len(lengths)
    if not N:
        return {}
    if avgdl is None:
        avgdl = sum(lengths.values()) / N

    scores = defaultdict(float)
    for term in tokenize(query):
        postings = index.get(term)
        if not postings:
            continue
        df = len(postings)
        idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
        for doc_id, tf in postings:
            norm = tf + k1 * (1 - b + b * lengths[doc_id] / avgdl)
            scores[doc_id] += idf * tf * (k1 + 1) / norm

    return dict(scores)

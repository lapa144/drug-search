import numpy as np

from .embed import encode_queries


SYSTEM = "You write short passages in the style of US drug labels."
PROMPT = """Write a short passage (60-100 words) from a US drug label that answers the question below. Use the wording of drug labels. Return only the passage.

Question: {query}"""


def hyde_passage(llm, query):
    return llm.chat(SYSTEM, PROMPT.format(query=query), max_tokens=200)


def hyde_vector(encoder, query, passage):
    """Складываем вектор запроса и вектор гипотетического фрагмента и нормируем сумму.

    Фрагмент кодируем как документ, без префикса запроса.
    """
    q = encode_queries(encoder, [query])[0]
    h = encoder.encode([passage], normalize_embeddings=True, show_progress_bar=False)[0]
    v = q + h
    return v / np.linalg.norm(v)

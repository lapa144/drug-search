import re


# Оставляем no, not и without для запросов с отрицанием.
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can",
    "did", "do", "does", "for", "from", "had", "has", "have", "how",
    "i", "if", "in", "is", "it", "its", "me", "my", "of", "on", "or",
    "s", "should", "that", "the", "their", "these", "this", "to", "was",
    "were", "what", "when", "which", "while", "why", "with", "you", "your",
}


def tokenize(text):
    lower_text = text.lower()
    # Десятичные числа и последовательности букв и цифр.
    tokens = re.findall(r"\d+\.\d+|[^\W_]+", lower_text)
    return [token for token in tokens if token not in STOP_WORDS]

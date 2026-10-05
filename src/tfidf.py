"""Мінімальна реалізація TF-IDF / косинусної схожості без зовнішніх ML-бібліотек."""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

from .tokenize import tokenize


def build_tfidf_matrix(
    documents: Sequence[str],
) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Побудувати TF-IDF вектори для списку документів.

    Returns:
        vectors: список розріджених dict term -> tfidf_weight
        idf: словник term -> idf
    """
    tokenized = [tokenize(doc) for doc in documents]
    n_docs = len(tokenized)
    df: Counter[str] = Counter()
    for tokens in tokenized:
        df.update(set(tokens))

    idf: dict[str, float] = {}
    for term, freq in df.items():
        # Згладжений IDF, щоб уникнути ділення на нуль і log(1)=0 для df=n
        idf[term] = math.log((1 + n_docs) / (1 + freq)) + 1.0

    vectors: list[dict[str, float]] = []
    for tokens in tokenized:
        tf = Counter(tokens)
        length = len(tokens) or 1
        vec: dict[str, float] = {}
        for term, count in tf.items():
            vec[term] = (count / length) * idf[term]
        vectors.append(vec)
    return vectors, idf


def vectorize_query(query: str, idf: dict[str, float]) -> dict[str, float]:
    tokens = tokenize(query)
    tf = Counter(tokens)
    length = len(tokens) or 1
    return {
        term: (count / length) * idf.get(term, 0.0)
        for term, count in tf.items()
        if term in idf
    }


def _l2_norm(vec: dict[str, float]) -> float:
    return math.sqrt(sum(w * w for w in vec.values()))


def cosine_similarity(
    a: dict[str, float],
    b: dict[str, float],
    *,
    norm_a: float | None = None,
    norm_b: float | None = None,
) -> float:
    """Косинусна подібність розріджених векторів.

    Порожній вектор або нульова норма → 0.0. Норми можна передати заздалегідь,
    щоб не перераховувати норму запиту для кожного документа.
    """
    if not a or not b:
        return 0.0
    # Ітеруємо менший словник
    left, right = (a, b) if len(a) <= len(b) else (b, a)
    dot = 0.0
    for term, wa in left.items():
        wb = right.get(term)
        if wb is not None:
            dot += wa * wb
    na = _l2_norm(a) if norm_a is None else norm_a
    nb = _l2_norm(b) if norm_b is None else norm_b
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def rank_documents(
    documents: Sequence[str],
    query: str,
) -> list[tuple[int, float]]:
    """Повернути (index, score) за спаданням косинусної TF-IDF схожості."""
    if not documents:
        return []
    vectors, idf = build_tfidf_matrix(documents)
    q = vectorize_query(query, idf)
    if not q:
        return [(i, 0.0) for i in range(len(documents))]
    q_norm = _l2_norm(q)
    scored = [
        (i, cosine_similarity(q, vectors[i], norm_a=q_norm))
        for i in range(len(documents))
    ]
    scored.sort(key=lambda x: (-x[1], x[0]))
    return scored

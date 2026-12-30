"""Shared text preprocessing module for the Local Vector Space Search Engine (CS485).

Both `src/indexer.py` (offline indexing) and `src/searcher.py` (online querying)
call the exact same deterministic `preprocess(text)` function to guarantee
token-space symmetry between indexed documents and user queries.

Pipeline stages:
    1. Case folding and alphanumeric tokenization (drops 1-character tokens).
    2. Stopword removal using a static local English stopword set (no runtime downloads).
    3. Porter stemming via `nltk.stem.PorterStemmer`.
"""

from __future__ import annotations

import re

from nltk.stem import PorterStemmer

# Compiled once at import time for consistent, fast alphanumeric tokenization.
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Module-level Porter Stemmer instance (pure algorithmic stemmer; no NLTK data required).
_STEMMER = PorterStemmer()

# Static local English stopword set (based on standard NLTK/Snowball English stopwords).
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "ain", "all", "am",
        "an", "and", "any", "are", "aren", "as", "at", "be", "because", "been",
        "before", "being", "below", "between", "both", "but", "by", "can", "could",
        "couldn", "did", "didn", "do", "does", "doesn", "doing", "don", "down",
        "during", "each", "few", "for", "from", "further", "had", "hadn", "has",
        "hasn", "have", "haven", "having", "he", "her", "here", "hers", "herself",
        "him", "himself", "his", "how", "if", "in", "into", "is", "isn", "it",
        "its", "itself", "just", "ll", "ma", "me", "might", "mightn", "more",
        "most", "must", "mustn", "my", "myself", "needn", "no", "nor", "not",
        "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours",
        "ourselves", "out", "over", "own", "re", "same", "shan", "she", "should",
        "shouldn", "so", "some", "such", "than", "that", "the", "their", "theirs",
        "them", "themselves", "then", "there", "these", "they", "this", "those",
        "through", "to", "too", "under", "until", "up", "ve", "very", "was",
        "wasn", "we", "were", "weren", "what", "when", "where", "which", "while",
        "who", "whom", "why", "will", "with", "won", "would", "wouldn", "you",
        "your", "yours", "yourself", "yourselves",
    }
)


def preprocess(text: str) -> list[str]:
    """Normalize, tokenize, filter stopwords, and Porter-stem input text.

    Args:
        text: Raw document or query text.

    Returns:
        Ordered list of stemmed alphanumeric tokens (length >= 2, non-stopword).
    """
    if not text:
        return []

    raw_tokens = _TOKEN_RE.findall(text.lower())
    return [
        _STEMMER.stem(token)
        for token in raw_tokens
        if len(token) > 1 and token not in STOPWORDS
    ]

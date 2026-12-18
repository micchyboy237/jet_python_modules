"""
Optimized co-occurring n-gram finder.

Key changes vs. the original:
  - spaCy pipeline is loaded once with unused components disabled.
  - Documents are processed in batches via nlp.pipe.
  - Internally n-grams are tuples of tokens, not strings.
  - Token rule matches the original regex: ASCII letters/digits only.
  - Pairs are only built from n-grams that are frequent enough (df >= min_docs).
  - The substring check runs once per surviving pair, after counting.
"""

from __future__ import annotations

import re
from collections import defaultdict
from itertools import combinations
from typing import Dict, Iterable, Iterator, List, Sequence, Set, Tuple

import spacy

# Only the tagger is needed for POS tags.
nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "lemmatizer"])

ALLOWED_POS: Set[str] = {"NOUN", "PROPN", "VERB", "ADJ"}

# Regex for valid tokens: ASCII letters only, may have dashes between letters
# Examples: "hello", "well-known", "state-of-the-art"
# Invalid: "hello123", "hello@", "-hello", "hello-", "hello--world"
TOKEN_PATTERN = r"^[a-zA-Z]+(?:-[a-zA-Z]+)*$"
TOKEN_REGEX = re.compile(TOKEN_PATTERN)

Token = str
Ngram = Tuple[Token, ...]  # internal representation
NgramStr = str  # external representation


# ---------------------------------------------------------------------------
# Token / n-gram helpers
# ---------------------------------------------------------------------------
def _is_valid_token(tok) -> bool:
    """
    Check if token is valid.

    Rules:
    - Must have allowed POS tag (NOUN, PROPN, VERB, ADJ)
    - Must match regex: ASCII letters only, may have dashes between letters
    - Examples: "hello", "well-known", "state-of-the-art"
    - Invalid: "hello123", "hello@", "-hello", "hello-", "hello--world"
    """
    text = tok.text

    # First check POS
    if tok.pos_ not in ALLOWED_POS:
        return False

    # Then check the token format using regex
    # The regex ensures:
    # - Starts with one or more ASCII letters
    # - Optionally followed by groups of (dash + one or more ASCII letters)
    # - No numbers, no special chars, no leading/trailing/consecutive dashes
    if TOKEN_REGEX.fullmatch(text):
        return True

    return False


def generate_ngrams(
    tokens: Sequence[Token], ngram_range: Tuple[int, int] = (1, 1)
) -> List[Ngram]:
    """Generate n-grams as tuples of tokens within the specified range."""
    lo, hi = ngram_range
    if lo < 1 or hi < lo:
        raise ValueError(f"invalid ngram_range: {ngram_range}")
    ngrams: List[Ngram] = []
    n_tokens = len(tokens)
    for n in range(lo, hi + 1):
        if n > n_tokens:
            break
        for i in range(n_tokens - n + 1):
            ngrams.append(tuple(tokens[i : i + n]))
    return ngrams


def _iter_tokenized_docs(
    documents: Iterable[str],
    ngram_range: Tuple[int, int] = (1, 1),
    batch_size: int = 64,
) -> Iterator[Set[Ngram]]:
    """Yield, for each document, the set of valid n-gram tuples."""
    # `d or ""` turns None/empty docs into empty text instead of crashing.
    for doc in nlp.pipe((d or "" for d in documents), batch_size=batch_size):
        tokens: List[Token] = [tok.text.lower() for tok in doc if _is_valid_token(tok)]
        yield set(generate_ngrams(tokens, ngram_range))


def tokenize_document(
    doc: str, ngram_range: Tuple[int, int] = (1, 1)
) -> List[NgramStr]:
    """Tokenize one document; return n-grams as space-joined strings."""
    if not doc or not doc.strip():
        return []
    spacy_doc = nlp(doc)
    tokens: List[Token] = [
        tok.text.lower() for tok in spacy_doc if _is_valid_token(tok)
    ]
    return [" ".join(g) for g in generate_ngrams(tokens, ngram_range)]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _is_subspan(a: Ngram, b: Ngram) -> bool:
    """True if one n-gram is a contiguous sub-span of the other."""
    if len(a) > len(b):
        a, b = b, a
    la, lb = len(a), len(b)
    if la == 0:
        return True
    for i in range(lb - la + 1):
        if b[i : i + la] == a:
            return True
    return False


def _sort_key(pair: Tuple[Ngram, Ngram, int]) -> Tuple[int, int, int, str, str]:
    """Count desc, total tokens desc, longest n-gram desc, then alphabetical."""
    a, b, count = pair
    la, lb = len(a), len(b)
    return (-count, -(la + lb), -max(la, lb), " ".join(a), " ".join(b))


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def find_cooccurring_words(
    documents: Sequence[str],
    min_docs: int = 2,
    ngram_range: Tuple[int, int] = (1, 1),
    batch_size: int = 64,
    prune_subspans: bool = True,
) -> List[Tuple[NgramStr, NgramStr, int]]:
    """
    Find n-gram pairs that co-occur in at least `min_docs` documents.

    Pass 1: tokenize every doc once; record document frequency per n-gram.
    Pass 2: keep only n-grams with df >= min_docs, then count pairs per doc.
    Final : drop pairs below min_docs, drop sub-span pairs, sort.
    """
    if min_docs < 1:
        raise ValueError("min_docs must be >= 1")
    if not documents:
        return []

    # ---- Pass 1: tokenize + document frequency ----------------------------
    doc_ngrams: List[Set[Ngram]] = list(
        _iter_tokenized_docs(documents, ngram_range, batch_size)
    )

    df: Dict[Ngram, int] = defaultdict(int)
    for ngrams in doc_ngrams:
        for g in ngrams:
            df[g] += 1

    frequent: Set[Ngram] = {g for g, c in df.items() if c >= min_docs}

    # ---- Pass 2: count pairs (no sub-span check here) ---------------------
    pair_counts: Dict[Tuple[Ngram, Ngram], int] = defaultdict(int)
    for ngrams in doc_ngrams:
        survivors = sorted(g for g in ngrams if g in frequent)
        if len(survivors) < 2:
            continue
        for a, b in combinations(survivors, 2):
            pair_counts[(a, b)] += 1

    # ---- Filter (cheap check first), then sub-span check once per pair ----
    results: List[Tuple[Ngram, Ngram, int]] = []
    for (a, b), c in pair_counts.items():
        if c < min_docs:
            continue
        if prune_subspans and _is_subspan(a, b):
            continue
        results.append((a, b, c))

    results.sort(key=_sort_key)
    return [(" ".join(a), " ".join(b), c) for a, b, c in results]


__all__ = [
    "generate_ngrams",
    "tokenize_document",
    "find_cooccurring_words",
]

"""
Optimized co-occurring n-gram finder with enhanced multi-ngram support.

Key changes vs. the original:
  - spaCy pipeline is loaded once with unused components disabled.
  - Documents are processed in batches via nlp.pipe.
  - Internally n-grams are tuples of tokens, not strings.
  - Token rule matches the original regex: ASCII letters/digits only.
  - Pairs are only built from n-grams that are frequent enough (df >= min_docs).
  - The substring check runs once per surviving pair, after counting.
  - ENHANCED: Supports finding co-occurrences of up to n n-grams per document.
  - ENHANCED: Returns typed dicts with comprehensive information per item.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import (
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    TypedDict,
)

import spacy

# Only the tagger is needed for POS tags.
nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "lemmatizer"])

ALLOWED_POS: Set[str] = {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}

Token = str
Ngram = Tuple[Token, ...]  # internal representation
NgramStr = str  # external representation


# ---------------------------------------------------------------------------
# Typed dict definitions
# ---------------------------------------------------------------------------
class CooccurrenceItem(TypedDict):
    """Represents a single co-occurrence relationship."""

    ngrams: List[NgramStr]  # List of co-occurring n-grams
    count: int  # Number of documents where all n-grams co-occur
    total_tokens: int  # Total number of tokens across all n-grams
    max_ngram_length: int  # Length of the longest n-gram
    document_ids: Optional[
        List[int]
    ]  # Optional: indices of documents containing this co-occurrence


class CooccurrenceResult(TypedDict):
    """Complete result for a co-occurrence analysis."""

    items: List[CooccurrenceItem]
    metadata: Dict[str, any]


# ---------------------------------------------------------------------------
# Token / n-gram helpers
# ---------------------------------------------------------------------------
def _is_valid_token(tok) -> bool:
    """Same rule as the old regex ^[a-zA-Z0-9]+$ (ASCII letters/digits only)."""
    text = tok.text
    return tok.pos_ in ALLOWED_POS and text.isascii() and text.isalnum()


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
) -> Iterator[Tuple[Set[Ngram], int]]:
    """Yield, for each document, a tuple of (set of valid n-gram tuples, doc_index)."""
    for idx, doc in enumerate(
        nlp.pipe((d or "" for d in documents), batch_size=batch_size)
    ):
        tokens: List[Token] = [tok.text.lower() for tok in doc if _is_valid_token(tok)]
        yield set(generate_ngrams(tokens, ngram_range)), idx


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


def _has_any_subspan(ngrams: Tuple[Ngram, ...]) -> bool:
    """Check if any n-gram in the tuple is a subspan of another."""
    for i in range(len(ngrams)):
        for j in range(len(ngrams)):
            if i != j and _is_subspan(ngrams[i], ngrams[j]):
                return True
    return False


def _sort_key_multi(item: Dict) -> Tuple[int, int, int, str]:
    """Sort key for multi-ngram co-occurrences."""
    ngrams_str = item["ngrams"]
    count = item["count"]
    total_tokens = item["total_tokens"]
    max_ngram_length = item["max_ngram_length"]

    # Create a sortable string representation
    ngrams_joined = "|".join(sorted(ngrams_str))

    return (-count, -total_tokens, -max_ngram_length, ngrams_joined)


# ---------------------------------------------------------------------------
# Main entry point - Enhanced version
# ---------------------------------------------------------------------------
def find_cooccurring_ngrams(
    documents: Sequence[str],
    min_docs: int = 2,
    ngram_range: Tuple[int, int] = (1, 1),
    max_cooccurrence_size: int = 2,
    batch_size: int = 64,
    prune_subspans: bool = True,
    track_document_ids: bool = False,
) -> List[CooccurrenceItem]:
    """
    Find n-gram groups that co-occur in at least `min_docs` documents.

    Args:
        documents: Sequence of text documents to analyze
        min_docs: Minimum number of documents where n-grams must co-occur
        ngram_range: Tuple specifying (min_n, max_n) for n-gram generation
        max_cooccurrence_size: Maximum number of n-grams to find co-occurring together (2 = pairs, 3 = triplets, etc.)
        batch_size: Batch size for spaCy processing
        prune_subspans: Whether to remove n-grams that are substrings of others
        track_document_ids: Whether to track which documents contain each co-occurrence

    Returns:
        List of CooccurrenceItem dicts, sorted by frequency and relevance
    """
    if min_docs < 1:
        raise ValueError("min_docs must be >= 1")
    if max_cooccurrence_size < 2:
        raise ValueError("max_cooccurrence_size must be >= 2")
    if not documents:
        return []

    # ---- Pass 1: tokenize + document frequency ----------------------------
    doc_ngrams_with_idx: List[Tuple[Set[Ngram], int]] = list(
        _iter_tokenized_docs(documents, ngram_range, batch_size)
    )

    doc_ngrams = [ngrams for ngrams, _ in doc_ngrams_with_idx]
    doc_indices = [idx for _, idx in doc_ngrams_with_idx]

    df: Dict[Ngram, int] = defaultdict(int)
    for ngrams in doc_ngrams:
        for g in ngrams:
            df[g] += 1

    frequent: Set[Ngram] = {g for g, c in df.items() if c >= min_docs}

    # ---- Pass 2: count multi-ngram co-occurrences -------------------------
    # For efficiency, we'll build up from pairs to larger groups
    # First, count pairs as before
    pair_counts: Dict[Tuple[Ngram, Ngram], int] = defaultdict(int)
    pair_doc_ids: Dict[Tuple[Ngram, Ngram], Set[int]] = (
        defaultdict(set) if track_document_ids else None
    )

    for doc_idx, ngrams in enumerate(doc_ngrams):
        survivors = sorted(g for g in ngrams if g in frequent)
        if len(survivors) < 2:
            continue

        # Generate all combinations up to max_cooccurrence_size
        for size in range(2, min(max_cooccurrence_size + 1, len(survivors) + 1)):
            for combo in combinations(survivors, size):
                # Use frozenset for consistent hashing regardless of order
                combo_key = tuple(sorted(combo))
                pair_counts[combo_key] += 1
                if track_document_ids and pair_doc_ids is not None:
                    pair_doc_ids[combo_key].add(doc_idx)

    # ---- Filter and process results ---------------------------------------
    results: List[CooccurrenceItem] = []

    for combo, count in pair_counts.items():
        if count < min_docs:
            continue

        # Check for subspans if pruning is enabled
        if prune_subspans and _has_any_subspan(combo):
            continue

        # Convert to string representation
        ngrams_str = [" ".join(ngram) for ngram in combo]

        # Calculate metadata
        total_tokens = sum(len(ngram) for ngram in combo)
        max_ngram_length = max(len(ngram) for ngram in combo)

        item: CooccurrenceItem = {
            "ngrams": ngrams_str,
            "count": count,
            "total_tokens": total_tokens,
            "max_ngram_length": max_ngram_length,
            "document_ids": sorted(list(pair_doc_ids[combo]))
            if track_document_ids and pair_doc_ids
            else None,
        }

        results.append(item)

    # Sort results
    results.sort(key=_sort_key_multi)

    return results


def find_cooccurring_words(
    documents: Sequence[str],
    min_docs: int = 2,
    ngram_range: Tuple[int, int] = (1, 1),
    batch_size: int = 64,
    prune_subspans: bool = True,
) -> List[Tuple[NgramStr, NgramStr, int]]:
    """
    Legacy function: Find n-gram pairs that co-occur in at least `min_docs` documents.

    This maintains backward compatibility with the original API.
    For enhanced functionality, use find_cooccurring_ngrams instead.
    """
    enhanced_results = find_cooccurring_ngrams(
        documents=documents,
        min_docs=min_docs,
        ngram_range=ngram_range,
        max_cooccurrence_size=2,  # Pairs only
        batch_size=batch_size,
        prune_subspans=prune_subspans,
        track_document_ids=False,
    )

    # Convert back to original format for backward compatibility
    legacy_results = []
    for item in enhanced_results:
        if len(item["ngrams"]) == 2:
            legacy_results.append((item["ngrams"][0], item["ngrams"][1], item["count"]))

    return legacy_results


__all__ = [
    "generate_ngrams",
    "tokenize_document",
    "find_cooccurring_words",
    "find_cooccurring_ngrams",
    "CooccurrenceItem",
    "CooccurrenceResult",
]

"""
Optimized co-occurring n-gram finder using consistent splitting logic.
Key changes:
- Replaced spaCy tokenization with jet.wordnet.words.get_words to preserve hyphens.
- Removed strict TOKEN_REGEX validation that was stripping valid hyphenated tokens.
- Internally n-grams are still tuples of tokens (strings) for efficient comparison.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import (
    Any,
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

# Import the consistent word splitting logic
from jet.wordnet.words import get_words

# spaCy is no longer needed for tokenization in this module,
# but kept if other parts of the pipeline rely on it globally.
# For this specific file, we can remove the spacy load if not used elsewhere.
# However, to minimize side effects, we'll just stop using it for tokenization here.

ALLOWED_POS: Set[str] = {"NOUN", "PROPN", "VERB", "ADJ"}

Token = str
Ngram = Tuple[Token, ...]
NgramStr = str


class CooccurrenceItem(TypedDict):
    """Represents a single co-occurrence relationship."""

    ngrams: List[NgramStr]
    count: int
    percentage: float
    total_tokens: int
    max_ngram_length: int
    document_ids: Optional[List[int]]


class CooccurrenceResult(TypedDict):
    """Complete result for a co-occurrence analysis."""

    items: List[CooccurrenceItem]
    metadata: Dict[str, Any]


def generate_ngrams_from_tokens(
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
    batch_size: int = 64,  # batch_size kept for signature compatibility but ignored
) -> Iterator[Tuple[Set[Ngram], int]]:
    """
    Yield, for each document, a tuple of (set of valid n-gram tuples, doc_index).
    Uses jet.wordnet.words.get_words to ensure hyphens are preserved.
    """
    for idx, doc in enumerate(documents):
        if not doc or not doc.strip():
            yield set(), idx
            continue

        all_ngrams_set: Set[Ngram] = set()

        lo, hi = ngram_range
        if lo < 1 or hi < lo:
            raise ValueError(f"invalid ngram_range: {ngram_range}")

        for n in range(lo, hi + 1):
            # get_words with n=n gives us the n-grams directly as strings
            ngram_strings = get_words(doc, n=n)
            # Convert to tuples for consistent internal handling and lowercase
            for ng_str in ngram_strings:
                # Lowercase the entire n-gram string before splitting
                lower_ng_str = ng_str.lower()
                # Split by space to get tuple form.
                all_ngrams_set.add(tuple(lower_ng_str.split()))

        yield all_ngrams_set, idx


def tokenize_document(
    doc: str, ngram_range: Tuple[int, int] = (1, 1)
) -> List[NgramStr]:
    """Tokenize one document; return n-grams as space-joined strings."""
    if not doc or not doc.strip():
        return []

    lo, hi = ngram_range
    if lo < 1 or hi < lo:
        raise ValueError(f"invalid ngram_range: {ngram_range}")

    ngrams_str_list = []
    # get_words returns n-grams directly. We need to lowercase them.
    for n in range(lo, hi + 1):
        ngram_strings = get_words(doc, n=n)
        # Lowercase each n-gram string
        ngrams_str_list.extend([ng.lower() for ng in ngram_strings])

    return ngrams_str_list


def _is_subspan(a: Ngram, b: Ngram) -> bool:
    """True if one n-gram is a contiguous sub-span of the other."""
    if len(a) > len(b):
        a, b = b, a
    la, lb = len(a), len(b)
    if la == 0:
        return True
    # Check if tuple a exists within tuple b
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
    ngrams_joined = "|".join(sorted(ngrams_str))
    return (-count, -total_tokens, -max_ngram_length, ngrams_joined)


def find_cooccurring_words(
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
    Uses jet.wordnet.words.get_words for tokenization to preserve hyphens.
    """
    if min_docs < 1:
        raise ValueError("min_docs must be >= 1")
    if max_cooccurrence_size < 2:
        raise ValueError("max_cooccurrence_size must be >= 2")
    if not documents:
        return []

    total_docs = len(documents)

    # Use the updated iterator
    doc_ngrams_with_idx: List[Tuple[Set[Ngram], int]] = list(
        _iter_tokenized_docs(documents, ngram_range, batch_size)
    )

    doc_ngrams = [ngrams for ngrams, _ in doc_ngrams_with_idx]

    # Calculate Document Frequency (DF)
    df: Dict[Ngram, int] = defaultdict(int)
    for ngrams in doc_ngrams:
        for g in ngrams:
            df[g] += 1

    # Filter for frequent n-grams
    frequent: Set[Ngram] = {g for g, c in df.items() if c >= min_docs}

    pair_counts: Dict[Tuple[Ngram, ...], int] = defaultdict(int)
    pair_doc_ids: Dict[Tuple[Ngram, ...], Set[int]] = (
        defaultdict(set) if track_document_ids else None
    )

    for doc_idx, ngrams in enumerate(doc_ngrams):
        # Get survivors that are frequent
        survivors = sorted(g for g in ngrams if g in frequent)
        if len(survivors) < 2:
            continue

        # Generate combinations of n-grams
        for size in range(2, min(max_cooccurrence_size + 1, len(survivors) + 1)):
            for combo in combinations(survivors, size):
                combo_key = tuple(sorted(combo))
                pair_counts[combo_key] += 1
                if track_document_ids and pair_doc_ids is not None:
                    pair_doc_ids[combo_key].add(doc_idx)

    results: List[CooccurrenceItem] = []
    for combo, count in pair_counts.items():
        if count < min_docs:
            continue

        if prune_subspans and _has_any_subspan(combo):
            continue

        # Convert tuples back to strings for output
        ngrams_str = [" ".join(ngram) for ngram in combo]

        total_tokens = sum(len(ngram) for ngram in combo)
        max_ngram_length = max(len(ngram) for ngram in combo)

        percentage = round((count / total_docs) * 100, 2) if total_docs > 0 else 0.0

        item: CooccurrenceItem = {
            "ngrams": ngrams_str,
            "count": count,
            "percentage": percentage,
            "total_tokens": total_tokens,
            "max_ngram_length": max_ngram_length,
            "document_ids": sorted(list(pair_doc_ids[combo]))
            if track_document_ids and pair_doc_ids
            else None,
        }
        results.append(item)

    results.sort(key=_sort_key_multi)
    return results


__all__ = [
    "generate_ngrams_from_tokens",
    "tokenize_document",
    "find_cooccurring_words",
    "CooccurrenceItem",
    "CooccurrenceResult",
]

"""Shared pytest fixtures for word co-occurrence tests."""

from typing import List

import pytest


@pytest.fixture
def sample_documents() -> List[str]:
    """Provide sample documents for testing.

    Note: With POS filter (NOUN, PROPN, VERB, ADJ only),
    words like 'the', 'quick' (ADV), 'over' (ADP) are filtered out.
    We use content words that will pass the filter.
    """
    return [
        "dogs cats run play park",
        "cats dogs jump through garden",
        "lazy dogs sleep under trees",
        "fast animals play in gardens",
        "dogs and cats are fast brown",
    ]


@pytest.fixture
def empty_documents() -> List[str]:
    """Provide empty document list."""
    return []


@pytest.fixture
def single_document() -> List[str]:
    """Provide single document."""
    return ["dogs cats run jump"]


@pytest.fixture
def documents_with_special_chars() -> List[str]:
    """Provide documents with special characters and numbers."""
    return [
        "Test123 data456 analysis789",
        "Hello world! Special@chars#here",
        "Numbers 123 and letters ABC mixed",
    ]


@pytest.fixture
def documents_for_cooccurrence() -> List[str]:
    """Provide documents specifically designed for co-occurrence testing.

    All words are chosen to pass NOUN/PROPN/VERB/ADJ filter.
    """
    return [
        "apple banana cherry date",
        "apple banana cherry elderberry",
        "apple banana date elderberry",
        "apple cherry date elderberry",
        "banana cherry date elderberry",
    ]


@pytest.fixture
def documents_for_quadruplets() -> List[str]:
    """Provide documents with 4+ co-occurring n-grams for quadruplet testing."""
    return [
        "apple banana cherry date elderberry",
        "apple banana cherry date fig",
        "apple banana cherry date grape",
        "apple banana cherry date honeydew",
    ]


@pytest.fixture
def ngram_range_unigrams() -> tuple:
    """Provide unigram range."""
    return (1, 1)


@pytest.fixture
def ngram_range_bigrams() -> tuple:
    """Provide bigram range."""
    return (2, 2)


@pytest.fixture
def ngram_range_mixed() -> tuple:
    """Provide mixed n-gram range."""
    return (1, 2)

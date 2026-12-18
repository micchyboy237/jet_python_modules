"""Shared pytest fixtures for word co-occurrence tests."""

from typing import List

import pytest


@pytest.fixture
def sample_documents() -> List[str]:
    """Provide sample documents for testing."""
    return [
        "The quick brown fox jumps over the lazy dog",
        "A quick brown dog runs through the park",
        "The lazy fox sleeps under the tree",
        "Quick brown animals play in the park",
        "The dog and fox are quick and brown",
    ]


@pytest.fixture
def empty_documents() -> List[str]:
    """Provide empty document list."""
    return []


@pytest.fixture
def single_document() -> List[str]:
    """Provide single document."""
    return ["The quick brown fox jumps"]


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
    """Provide documents specifically designed for co-occurrence testing."""
    return [
        "apple banana cherry",
        "apple banana date",
        "apple cherry date",
        "banana cherry date",
        "apple banana cherry date",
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

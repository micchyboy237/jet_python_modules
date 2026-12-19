"""Shared fixtures for live integration tests."""

import pytest
import numpy as np


@pytest.fixture
def sample_texts():
    """Provide sample texts for testing."""
    return [
        "The quick brown fox jumps over the lazy dog",
        "A fast brown fox leaps over a sleepy dog",
        "Python is a programming language",
        "Java is also a programming language",
        "The weather is nice today",
    ]


@pytest.fixture
def similar_text_pair():
    """Provide a pair of similar texts."""
    return (
        "Machine learning is a subset of artificial intelligence",
        "ML is a branch of AI"
    )


@pytest.fixture
def dissimilar_text_pair():
    """Provide a pair of dissimilar texts."""
    return (
        "The cat sat on the mat",
        "Stock prices increased by 5 percent"
    )


@pytest.fixture
def sample_documents():
    """Provide sample documents with headers."""
    return [
        {"header": "Introduction to Python", "content": "Python basics...", "url": "http://example.com/1"},
        {"header": "Python Basics", "content": "More Python info...", "url": "http://example.com/2"},
        {"header": "JavaScript Guide", "content": "JS content...", "url": "http://example.com/3"},
    ]


@pytest.fixture
def embedding_models():
    """Provide list of available embedding models for testing."""
    return ["nomic-v2-moe", "all-minilm-l12"]

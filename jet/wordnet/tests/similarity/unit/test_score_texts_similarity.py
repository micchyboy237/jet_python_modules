"""Unit tests for score_texts_similarity function."""

import pytest
from jet.wordnet.similarity import score_texts_similarity


class TestScoreTextsSimilarity:
    """Tests for character-level similarity scoring."""

    def test_identical_texts(self):
        """Test identical texts have high similarity."""
        score = score_texts_similarity("hello", "hello")

        assert score == 1.0

    def test_completely_different(self):
        """Test completely different texts have low similarity."""
        score = score_texts_similarity("abc", "xyz")

        assert score == 0.0

    def test_partial_overlap(self):
        """Test partial overlap gives intermediate score."""
        score = score_texts_similarity("hello world", "hello there")

        assert 0.0 < score < 1.0

    def test_empty_strings(self):
        """Test empty strings."""
        score = score_texts_similarity("", "")

        assert score == 0.0

    def test_one_empty(self):
        """Test one empty string."""
        score = score_texts_similarity("hello", "")

        assert score == 0.0

    def test_isjunk_parameter(self):
        """Test isjunk parameter is accepted."""
        def isjunk(c):
            return c == ' '

        score = score_texts_similarity("hello", "hello", isjunk=isjunk)

        assert score >= 0  # Should not raise error

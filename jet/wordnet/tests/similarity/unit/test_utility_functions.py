"""Unit tests for utility functions."""

import pytest
from jet.wordnet.similarity import (
    get_ngrams_by_word,
    get_word_index_from_ngrams,
    has_approximately_same_word_placement,
    is_not_alnum,
    score_word_placement_similarity,
)


class TestIsNotAlnum:
    """Tests for is_not_alnum function."""

    def test_alphanumeric(self):
        """Test alphanumeric string."""
        assert is_not_alnum("hello123") is False

    def test_with_punctuation(self):
        """Test string with punctuation."""
        assert is_not_alnum("hello!") is True

    def test_with_space(self):
        """Test string with space."""
        assert is_not_alnum("hello world") is True

    def test_empty_string(self):
        """Test empty string."""
        assert is_not_alnum("") is True


class TestGetWordIndexFromNgrams:
    """Tests for get_word_index_from_ngrams function."""

    def test_word_found(self):
        """Test when word is found."""
        ngrams = ["hello world", "foo bar"]
        index = get_word_index_from_ngrams("hello", ngrams)

        assert index == 0

    def test_word_not_found(self):
        """Test when word is not found."""
        ngrams = ["hello world", "foo bar"]
        index = get_word_index_from_ngrams("baz", ngrams)

        assert index == -1

    def test_word_in_second_ngram(self):
        """Test when word is in second ngram."""
        ngrams = ["hello world", "foo bar"]
        index = get_word_index_from_ngrams("bar", ngrams)

        assert index == 1


class TestGetNgramsByWord:
    """Tests for get_ngrams_by_word function."""

    def test_unigrams(self):
        """Test unigram extraction."""
        ngrams = get_ngrams_by_word("hello", "hello world", n=1)

        assert "hello" in ngrams

    def test_bigrams(self):
        """Test bigram extraction."""
        ngrams = get_ngrams_by_word("hello", "hello world foo", n=2)

        assert "hello world" in ngrams

    def test_word_not_present(self):
        """Test when word is not in text."""
        ngrams = get_ngrams_by_word("baz", "hello world")

        assert ngrams == []

    def test_ignore_punctuation(self):
        """Test punctuation ignoring."""
        ngrams = get_ngrams_by_word("hello", "hello, world", ignore_punctuation=True)

        assert len(ngrams) > 0


class TestScoreWordPlacementSimilarity:
    """Tests for score_word_placement_similarity function."""

    def test_same_position(self):
        """Test same position gives high score."""
        score = score_word_placement_similarity("hello", "hello world", "hello world")

        assert score == pytest.approx(1.0, abs=0.01)

    def test_different_position(self):
        """Test different position gives lower score."""
        score = score_word_placement_similarity("hello", "hello world", "world hello")

        # Positions: 0 vs 1, max_len=2, diff=1/2=0.5, score=0.5
        assert score < 1.0
        assert score > 0.0

    def test_word_not_in_text(self):
        """Test when word not in text."""
        score = score_word_placement_similarity("baz", "hello world", "hello world")

        assert score == 0.0


class TestHasApproximatelySameWordPlacement:
    """Tests for has_approximately_same_word_placement function."""

    def test_consistent_placement(self):
        """Test consistent placement returns True."""
        result = has_approximately_same_word_placement(
            "hello", "hello world", ["hello there", "hello friend"], threshold=0.8
        )

        assert result is True

    def test_inconsistent_placement(self):
        """Test inconsistent placement returns False."""
        # "hello" at position 0 in "hello world"
        # "hello" at position 1 in "world hello"
        # diff = 1/2 = 0.5, score = 0.5 < 0.8
        result = has_approximately_same_word_placement(
            "hello", "hello world", ["world hello"], threshold=0.8
        )

        assert result is False

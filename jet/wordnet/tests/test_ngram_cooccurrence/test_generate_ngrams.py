"""Tests for generate_ngrams function."""

import pytest
from jet.wordnet.ngram_cooccurrence import generate_ngrams


class TestGenerateNgrams:
    """Test suite for generate_ngrams function."""

    def test_unigrams(self):
        """Test generation of unigrams."""
        tokens = ["the", "quick", "brown", "fox"]
        result = generate_ngrams(tokens, ngram_range=(1, 1))

        assert len(result) == 4
        assert result[0] == ("the",)
        assert result[1] == ("quick",)
        assert result[2] == ("brown",)
        assert result[3] == ("fox",)

    def test_bigrams(self):
        """Test generation of bigrams."""
        tokens = ["the", "quick", "brown", "fox"]
        result = generate_ngrams(tokens, ngram_range=(2, 2))

        assert len(result) == 3
        assert result[0] == ("the", "quick")
        assert result[1] == ("quick", "brown")
        assert result[2] == ("brown", "fox")

    def test_trigrams(self):
        """Test generation of trigrams."""
        tokens = ["the", "quick", "brown", "fox"]
        result = generate_ngrams(tokens, ngram_range=(3, 3))

        assert len(result) == 2
        assert result[0] == ("the", "quick", "brown")
        assert result[1] == ("quick", "brown", "fox")

    def test_mixed_ngrams(self):
        """Test generation of mixed n-grams (unigrams and bigrams)."""
        tokens = ["the", "quick", "brown"]
        result = generate_ngrams(tokens, ngram_range=(1, 2))

        # Should have 3 unigrams + 2 bigrams = 5 total
        assert len(result) == 5

        # Check unigrams
        assert ("the",) in result
        assert ("quick",) in result
        assert ("brown",) in result

        # Check bigrams
        assert ("the", "quick") in result
        assert ("quick", "brown") in result

    def test_empty_tokens(self):
        """Test with empty token list."""
        result = generate_ngrams([], ngram_range=(1, 1))
        assert result == []

    def test_single_token(self):
        """Test with single token."""
        tokens = ["hello"]

        # Unigrams should work
        result = generate_ngrams(tokens, ngram_range=(1, 1))
        assert len(result) == 1
        assert result[0] == ("hello",)

        # Bigrams should return empty
        result = generate_ngrams(tokens, ngram_range=(2, 2))
        assert result == []

    def test_invalid_ngram_range_low(self):
        """Test with invalid ngram_range where low < 1."""
        tokens = ["the", "quick"]

        with pytest.raises(ValueError, match="invalid ngram_range"):
            generate_ngrams(tokens, ngram_range=(0, 1))

    def test_invalid_ngram_range_order(self):
        """Test with invalid ngram_range where high < low."""
        tokens = ["the", "quick"]

        with pytest.raises(ValueError, match="invalid ngram_range"):
            generate_ngrams(tokens, ngram_range=(2, 1))

    def test_ngram_exceeds_token_count(self):
        """Test when n-gram size exceeds token count."""
        tokens = ["the", "quick"]

        # Requesting trigrams from 2 tokens should return empty
        result = generate_ngrams(tokens, ngram_range=(3, 3))
        assert result == []

    def test_large_ngram_range(self):
        """Test with large n-gram range."""
        tokens = ["a", "b", "c", "d", "e"]
        result = generate_ngrams(tokens, ngram_range=(1, 5))

        # Total n-grams: 5 + 4 + 3 + 2 + 1 = 15
        assert len(result) == 15

    def test_ngrams_are_tuples(self):
        """Verify that n-grams are returned as tuples."""
        tokens = ["the", "quick"]
        result = generate_ngrams(tokens, ngram_range=(1, 2))

        for ngram in result:
            assert isinstance(ngram, tuple)

    def test_ngrams_preserve_order(self):
        """Verify that n-grams preserve token order."""
        tokens = ["first", "second", "third"]
        result = generate_ngrams(tokens, ngram_range=(2, 2))

        assert result[0] == ("first", "second")
        assert result[1] == ("second", "third")

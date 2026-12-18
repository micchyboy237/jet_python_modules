"""Tests for tokenize_document function."""

import pytest
from jet.wordnet.ngram_cooccurrence import tokenize_document


class TestTokenizeDocument:
    """Test suite for tokenize_document function."""

    def test_simple_sentence(self):
        """Test tokenization of a simple sentence."""
        doc = "The quick brown fox"
        result = tokenize_document(doc, ngram_range=(1, 1))

        assert isinstance(result, list)
        assert all(isinstance(item, str) for item in result)
        assert len(result) > 0

    def test_empty_document(self):
        """Test with empty document."""
        result = tokenize_document("", ngram_range=(1, 1))
        assert result == []

    def test_whitespace_only(self):
        """Test with whitespace-only document."""
        result = tokenize_document("   \n\t  ", ngram_range=(1, 1))
        assert result == []

    def test_none_document(self):
        """Test with None document."""
        result = tokenize_document(None, ngram_range=(1, 1))
        assert result == []

    def test_unigrams_return_strings(self):
        """Test that unigrams are returned as strings."""
        doc = "hello world"
        result = tokenize_document(doc, ngram_range=(1, 1))

        assert "hello" in result
        assert "world" in result

    def test_bigrams_return_strings(self):
        """Test that bigrams are returned as space-joined strings."""
        doc = "hello beautiful world"
        result = tokenize_document(doc, ngram_range=(2, 2))

        assert "hello beautiful" in result
        assert "beautiful world" in result

    def test_mixed_ngrams(self):
        """Test mixed unigrams and bigrams."""
        doc = "hello world"
        result = tokenize_document(doc, ngram_range=(1, 2))

        # Should have unigrams and bigrams
        assert "hello" in result
        assert "world" in result
        assert "hello world" in result

    def test_lowercase_conversion(self):
        """Test that tokens are converted to lowercase."""
        doc = "Hello WORLD Test"
        result = tokenize_document(doc, ngram_range=(1, 1))

        assert "hello" in result
        assert "world" in result
        assert "test" in result

    def test_filters_invalid_tokens(self):
        """Test that invalid tokens (non-POS, special chars) are filtered."""
        doc = "Hello @world test123 the"
        result = tokenize_document(doc, ngram_range=(1, 1))

        # Should filter out @world but keep alphanumeric tokens
        assert "@world" not in result
        assert any("hello" in r or "test123" in r or "the" in r for r in result)

    def test_punctuation_handling(self):
        """Test handling of punctuation."""
        doc = "Hello, world! How are you?"
        result = tokenize_document(doc, ngram_range=(1, 1))

        # Punctuation should be handled by spaCy tokenizer
        assert len(result) > 0
        # Check that pure punctuation is not included
        assert "," not in result
        assert "!" not in result

    def test_numbers_included(self):
        """Test that numbers are included (alphanumeric)."""
        doc = "Test 123 data456"
        result = tokenize_document(doc, ngram_range=(1, 1))

        # Numbers should be included as they're alphanumeric
        assert len(result) > 0

    def test_special_characters_excluded(self):
        """Test that special characters are excluded."""
        doc = "Hello@world test#data"
        result = tokenize_document(doc, ngram_range=(1, 1))

        # Tokens with special chars should be filtered
        assert "@world" not in result
        assert "#data" not in result

    def test_long_document(self):
        """Test with a longer document."""
        doc = "The quick brown fox jumps over the lazy dog " * 10
        result = tokenize_document(doc, ngram_range=(1, 1))

        assert len(result) > 0
        # Should handle repetition correctly
        assert "the" in result
        assert "quick" in result

    def test_ngram_range_validation(self):
        """Test that invalid ngram_range raises error."""
        doc = "hello world"

        with pytest.raises(ValueError):
            tokenize_document(doc, ngram_range=(0, 1))

        with pytest.raises(ValueError):
            tokenize_document(doc, ngram_range=(2, 1))

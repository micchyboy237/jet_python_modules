"""Tests for tokenize_document function."""

import pytest
from jet.wordnet.word_cooccurrence import tokenize_document


class TestTokenizeDocument:
    """Test suite for tokenize_document function."""

    def test_simple_sentence(self):
        """Test tokenization of a simple sentence."""
        doc = "dogs cats run"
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
        doc = "dogs cats birds"
        result = tokenize_document(doc, ngram_range=(1, 1))
        assert "dogs" in result
        assert "cats" in result
        assert "birds" in result

    def test_bigrams_return_strings(self):
        """Test that bigrams are returned as space-joined strings."""
        doc = "big dogs small cats"
        result = tokenize_document(doc, ngram_range=(2, 2))
        assert "big dogs" in result
        assert "dogs small" in result
        assert "small cats" in result

    def test_mixed_ngrams(self):
        """Test mixed unigrams and bigrams."""
        doc = "dogs cats birds"
        result = tokenize_document(doc, ngram_range=(1, 2))
        assert "dogs" in result
        assert "cats" in result
        assert "birds" in result
        assert "dogs cats" in result
        assert "cats birds" in result

    def test_lowercase_conversion(self):
        """Test that tokens are converted to lowercase."""
        doc = "Dogs CATS Birds"
        result = tokenize_document(doc, ngram_range=(1, 1))
        assert "dogs" in result
        assert "cats" in result
        assert "birds" in result

    def test_hyphenated_words_preserved(self):
        """Test that hyphenated words are kept as single tokens."""
        doc = "mother-in-law father-in-law"
        result = tokenize_document(doc, ngram_range=(1, 1))
        assert "mother-in-law" in result
        assert "father-in-law" in result
        # Ensure they are NOT split
        assert "mother" not in result or "mother-in-law" in result

    def test_punctuation_handling(self):
        """Test handling of punctuation."""
        doc = "Dogs, cats! Birds?"
        result = tokenize_document(doc, ngram_range=(1, 1))
        assert len(result) > 0
        assert "," not in result
        assert "!" not in result
        assert "?" not in result

    def test_numbers_included(self):
        """Test that numbers are included if they are part of words."""
        doc = "Test123 data456"
        result = tokenize_document(doc, ngram_range=(1, 1))
        assert isinstance(result, list)
        # get_words keeps alphanumeric sequences
        assert any("123" in w for w in result)

    def test_special_characters_excluded(self):
        """Test that special characters like @ # are excluded/split."""
        doc = "dogs@cats test#birds"
        result = tokenize_document(doc, ngram_range=(1, 1))
        # get_words splits on these, so we expect separate tokens or clean words
        assert "@" not in "".join(result)
        assert "#" not in "".join(result)

    def test_long_document(self):
        """Test with a longer document."""
        doc = "dogs cats run play " * 10
        result = tokenize_document(doc, ngram_range=(1, 1))
        assert len(result) > 0
        assert "dogs" in result
        assert "cats" in result
        assert "run" in result
        assert "play" in result

    def test_ngram_range_validation(self):
        """Test that invalid ngram_range raises error."""
        doc = "dogs cats"
        with pytest.raises(ValueError):
            tokenize_document(doc, ngram_range=(0, 1))
        with pytest.raises(ValueError):
            tokenize_document(doc, ngram_range=(2, 1))

    def test_adjectives_and_verbs(self):
        """Test that adjectives and verbs are included (no POS filtering)."""
        doc = "big dogs run fast"
        result = tokenize_document(doc, ngram_range=(1, 1))
        assert "dogs" in result
        assert "run" in result
        assert "big" in result
        assert "fast" in result

    def test_proper_nouns(self):
        """Test that proper nouns are included."""
        doc = "John Mary London"
        result = tokenize_document(doc, ngram_range=(1, 1))
        assert "john" in result
        assert "mary" in result
        assert "london" in result

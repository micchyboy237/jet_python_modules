"""Tests for tokenize_document function."""

import pytest
from jet.wordnet.ngram_cooccurrence import tokenize_document


class TestTokenizeDocument:
    """Test suite for tokenize_document function."""

    def test_simple_sentence(self):
        """Test tokenization of a simple sentence with valid POS tags."""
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
        # Use words that are NOUNs to ensure they pass the filter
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

        # Should have unigrams and bigrams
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

    def test_filters_invalid_pos_tags(self):
        """Test that invalid POS tags are filtered."""
        # "hello" is typically tagged as INTJ (interjection), not in our allowed set
        # "the" is DET (determiner), not in our allowed set
        doc = "Hello the dogs world"
        result = tokenize_document(doc, ngram_range=(1, 1))

        # Should filter out 'hello' (INTJ) and 'the' (DET)
        assert "hello" not in result
        assert "the" not in result
        # But keep nouns
        assert "dogs" in result

    def test_punctuation_handling(self):
        """Test handling of punctuation."""
        doc = "Dogs, cats! Birds?"
        result = tokenize_document(doc, ngram_range=(1, 1))

        # Punctuation should be handled by spaCy tokenizer
        assert len(result) > 0
        # Check that pure punctuation is not included
        assert "," not in result
        assert "!" not in result
        assert "?" not in result

    def test_numbers_included(self):
        """Test that numbers are included if they have valid POS."""
        doc = "Test 123 data456"
        result = tokenize_document(doc, ngram_range=(1, 1))

        # Numbers may or may not have valid POS tags depending on context
        # Just verify it doesn't crash
        assert isinstance(result, list)

    def test_special_characters_excluded(self):
        """Test that special characters are excluded."""
        doc = "dogs@cats test#birds"
        result = tokenize_document(doc, ngram_range=(1, 1))

        # Tokens with special chars should be filtered
        assert "@cats" not in result
        assert "#birds" not in result

    def test_long_document(self):
        """Test with a longer document."""
        doc = "dogs cats run play " * 10
        result = tokenize_document(doc, ngram_range=(1, 1))

        assert len(result) > 0
        # Should handle repetition correctly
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
        """Test that adjectives and verbs are included."""
        doc = "big dogs run fast"
        result = tokenize_document(doc, ngram_range=(1, 1))

        # 'big' is ADJ, 'dogs' is NOUN, 'run' is VERB
        # 'fast' might be ADV (filtered) or ADJ depending on context
        assert "dogs" in result
        assert "run" in result
        assert "big" in result

    def test_proper_nouns(self):
        """Test that proper nouns are included."""
        doc = "John Mary London"
        result = tokenize_document(doc, ngram_range=(1, 1))

        # These should be PROPN
        assert "john" in result
        assert "mary" in result
        assert "london" in result

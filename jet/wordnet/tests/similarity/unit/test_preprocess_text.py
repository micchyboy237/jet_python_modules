"""Unit tests for preprocess_text function."""

import pytest
from jet.wordnet.similarity import preprocess_text


class TestPreprocessText:
    """Tests for text preprocessing."""

    def test_strips_whitespace(self):
        """Test that leading/trailing whitespace is stripped."""
        result = preprocess_text("  hello  ")

        assert result == "hello"

    def test_normalizes_internal_whitespace(self):
        """Test that internal whitespace is normalized."""
        result = preprocess_text("hello   world")

        assert result == "hello world"

    def test_multiple_spaces(self):
        """Test multiple spaces are collapsed."""
        result = preprocess_text("a    b    c")

        assert result == "a b c"

    def test_tabs_and_newlines(self):
        """Test tabs and newlines are normalized."""
        result = preprocess_text("hello\tworld\nnew")

        assert result == "hello world new"

    def test_empty_string(self):
        """Test empty string."""
        result = preprocess_text("")

        assert result == ""

    def test_only_whitespace(self):
        """Test string with only whitespace."""
        result = preprocess_text("   \t\n  ")

        assert result == ""

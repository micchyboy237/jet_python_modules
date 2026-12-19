"""Unit tests for has_close_match function."""

import pytest
from unittest.mock import patch
from jet.wordnet.similarity import has_close_match


class TestHasCloseMatch:
    """Tests for close match detection."""

    @patch('jet.wordnet.similarity.filter_highest_similarity')
    def test_finds_close_match(self, mock_filter):
        """Test that close match is detected."""
        mock_filter.return_value = {
            "best_match": "match",
            "best_score": 0.85,
            "best_index": 0,
        }

        result = has_close_match("query", ["text1", "text2"], threshold=0.7)

        assert result is True

    @patch('jet.wordnet.similarity.filter_highest_similarity')
    def test_no_close_match(self, mock_filter):
        """Test when no close match exists."""
        mock_filter.return_value = {
            "best_match": "",
            "best_score": 0.0,
            "best_index": -1,
        }

        result = has_close_match("query", ["text1"], threshold=0.7)

        assert result is False

    def test_empty_texts(self):
        """Test with empty text list."""
        result = has_close_match("query", [])

        assert result is False

    @patch('jet.wordnet.similarity.filter_highest_similarity')
    def test_threshold_passed_through(self, mock_filter):
        """Test that threshold is passed through."""
        mock_filter.return_value = {"best_index": 0, "best_score": 0.8, "best_match": "m"}

        has_close_match("q", ["t"], threshold=0.9)

        call_kwargs = mock_filter.call_args[1]
        assert call_kwargs['threshold'] == 0.9

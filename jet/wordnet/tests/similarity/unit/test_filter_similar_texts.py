"""Unit tests for filter_similar_texts and filter_different_texts functions."""

import pytest
from unittest.mock import patch
from jet.wordnet.similarity import filter_similar_texts, filter_different_texts


class TestFilterSimilarTexts:
    """Tests for filtering similar texts."""

    @patch('jet.wordnet.similarity.get_text_groups')
    def test_removes_duplicates(self, mock_groups):
        """Test that duplicates are removed."""
        mock_groups.return_value = [
            ["original", "duplicate1", "duplicate2"],
            ["unique"],
        ]

        result = filter_similar_texts(["orig", "dup1", "dup2", "uniq"])

        assert len(result) == 2
        assert "original" in result
        assert "unique" in result

    @patch('jet.wordnet.similarity.get_text_groups')
    def test_keeps_first_from_each_group(self, mock_groups):
        """Test that first text from each group is kept."""
        mock_groups.return_value = [
            ["first", "second"],
            ["third"],
        ]

        result = filter_similar_texts(["a", "b", "c"])

        assert result == ["first", "third"]

    def test_empty_list(self):
        """Test with empty list."""
        result = filter_similar_texts([])

        assert result == []


class TestFilterDifferentTexts:
    """Tests for filtering different texts."""

    @patch('jet.wordnet.similarity.filter_similar_texts')
    def test_alias_works(self, mock_filter):
        """Test that filter_different_texts is alias."""
        mock_filter.return_value = ["result"]

        result = filter_different_texts(["texts"])

        assert result == ["result"]
        mock_filter.assert_called_once()

"""Unit tests for search_similarities function."""

import pytest
from unittest.mock import patch
from jet.wordnet.similarity import search_similarities


class TestSearchSimilarities:
    """Tests for similarity search."""

    @patch('jet.wordnet.similarity.vector_search')
    def test_basic_search(self, mock_vector_search):
        """Test basic similarity search."""
        mock_vector_search.return_value = [
            {"rank": 1, "index": 0, "score": 0.9, "text": "match1"},
            {"rank": 2, "index": 2, "score": 0.7, "text": "match2"},
        ]

        result = search_similarities("query", ["c1", "c2", "c3"])

        assert len(result) == 2
        assert result[0]['text'] == "match1"
        assert result[0]['score'] == 0.9

    @patch('jet.wordnet.similarity.vector_search')
    def test_threshold_filtering(self, mock_vector_search):
        """Test threshold filtering."""
        mock_vector_search.return_value = [
            {"rank": 1, "index": 0, "score": 0.9, "text": "high"},
            {"rank": 2, "index": 1, "score": 0.4, "text": "low"},
        ]

        result = search_similarities("q", ["c1", "c2"], threshold=0.5)

        assert len(result) == 1
        assert result[0]['text'] == "high"

    @patch('jet.wordnet.similarity.vector_search')
    def test_top_n_limit(self, mock_vector_search):
        """Test top_n parameter."""
        mock_vector_search.return_value = [
            {"rank": 1, "index": 0, "score": 0.9, "text": "t1"},
        ]

        result = search_similarities("q", ["c1", "c2"], top_n=1)

        mock_vector_search.assert_called_once()
        call_kwargs = mock_vector_search.call_args[1]
        assert call_kwargs['top_n'] == 1

    def test_empty_candidates(self):
        """Test with empty candidates."""
        result = search_similarities("query", [])

        assert result == []

    @patch('jet.wordnet.similarity.vector_search')
    def test_model_name_passed(self, mock_vector_search):
        """Test that model_name is passed to vector_search."""
        mock_vector_search.return_value = []

        search_similarities("q", ["c"], model_name="all-minilm-l12")

        call_kwargs = mock_vector_search.call_args[1]
        assert call_kwargs['embed_model'] == "all-minilm-l12"

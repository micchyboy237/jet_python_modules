"""Unit tests for filter_highest_similarity function."""

import pytest
import numpy as np
from unittest.mock import patch
from jet.wordnet.similarity import filter_highest_similarity


class TestFilterHighestSimilarity:
    """Tests for highest similarity filtering."""

    @patch('jet.wordnet.similarity._embed_combined')
    @patch('jet.wordnet.similarity.cosine_similarity')
    def test_finds_best_match(self, mock_cosine, mock_embed):
        """Test that best match is found."""
        mock_embed.return_value = (
            np.array([[0.1, 0.2]]),
            np.array([[0.3, 0.4], [0.5, 0.6], [0.7, 0.8]])
        )
        mock_cosine.return_value = np.array([[0.6, 0.9, 0.7]])

        result = filter_highest_similarity("query", ["c1", "c2", "c3"])

        assert result['best_match'] == "c2"
        assert result['best_score'] == 0.9
        assert result['best_index'] == 1

    @patch('jet.wordnet.similarity._embed_combined')
    @patch('jet.wordnet.similarity.cosine_similarity')
    def test_threshold_filtering(self, mock_cosine, mock_embed):
        """Test threshold filtering."""
        mock_embed.return_value = (
            np.array([[0.1]]),
            np.array([[0.2]])
        )
        mock_cosine.return_value = np.array([[0.4]])

        result = filter_highest_similarity("q", ["c"], threshold=0.5)

        assert result['best_match'] == ""
        assert result['best_score'] == 0.0
        assert result['best_index'] == -1

    def test_empty_candidates_raises_error(self):
        """Test that empty candidates raises ValueError."""
        with pytest.raises(ValueError, match="Candidates list cannot be empty"):
            filter_highest_similarity("query", [])

    @patch('jet.wordnet.similarity._embed_combined')
    @patch('jet.wordnet.similarity.cosine_similarity')
    def test_dot_metric(self, mock_cosine, mock_embed):
        """Test dot product metric."""
        mock_embed.return_value = (
            np.array([[0.5, 0.5]]),
            np.array([[0.5, 0.5]])
        )

        result = filter_highest_similarity("q", ["c"], similarity_metric="dot")

        assert result['best_index'] == 0

    @patch('jet.wordnet.similarity._embed_combined')
    @patch('jet.wordnet.similarity.cosine_similarity')
    def test_euclidean_metric(self, mock_cosine, mock_embed):
        """Test euclidean metric."""
        mock_embed.return_value = (
            np.array([[0.1]]),
            np.array([[0.2]])
        )

        result = filter_highest_similarity("q", ["c"], similarity_metric="euclidean")

        assert result['best_index'] == 0

    @patch('jet.wordnet.similarity._embed_combined')
    def test_invalid_metric_raises_error(self, mock_embed):
        """Test that invalid metric raises ValueError."""
        mock_embed.return_value = (np.array([[0.1]]), np.array([[0.2]]))

        with pytest.raises(ValueError, match="Unknown metric"):
            filter_highest_similarity("q", ["c"], similarity_metric="invalid")

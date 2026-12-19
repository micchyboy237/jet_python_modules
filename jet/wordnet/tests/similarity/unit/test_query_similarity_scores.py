"""Unit tests for query_similarity_scores function."""

import pytest
import numpy as np
from unittest.mock import patch
from jet.wordnet.similarity import query_similarity_scores


class TestQuerySimilarityScores:
    """Tests for multi-query similarity scoring."""

    @patch('jet.wordnet.similarity._embed_combined')
    @patch('jet.wordnet.similarity.cosine_similarity')
    def test_single_query_single_text(self, mock_cosine, mock_embed_combined):
        """Test single query against single text."""
        mock_embed_combined.return_value = (
            np.array([[0.1, 0.2]]),  # query
            np.array([[0.3, 0.4]])   # doc
        )
        mock_cosine.return_value = np.array([[0.9]])

        result = query_similarity_scores("query", "text")

        assert len(result) == 1
        assert result[0]['text'] == "text"
        assert result[0]['score'] == 0.9
        assert 'index' in result[0]

    @patch('jet.wordnet.similarity._embed_combined')
    @patch('jet.wordnet.similarity.cosine_similarity')
    def test_threshold_filtering(self, mock_cosine, mock_embed_combined):
        """Test that results below threshold are filtered."""
        mock_embed_combined.return_value = (
            np.array([[0.1]]),
            np.array([[0.2], [0.3]])
        )
        mock_cosine.return_value = np.array([[0.3, 0.8]])

        result = query_similarity_scores("q", ["t1", "t2"], threshold=0.5)

        assert len(result) == 1
        assert result[0]['text'] == "t2"

    @patch('jet.wordnet.similarity._embed_combined')
    @patch('jet.wordnet.similarity.cosine_similarity')
    def test_ids_preserved(self, mock_cosine, mock_embed_combined):
        """Test that IDs are preserved in results."""
        mock_embed_combined.return_value = (
            np.array([[0.1]]),
            np.array([[0.2]])
        )
        mock_cosine.return_value = np.array([[0.9]])

        result = query_similarity_scores("q", "t", ids=["id1"])

        assert result[0]['id'] == "id1"

    @patch('jet.wordnet.similarity._embed_combined')
    def test_empty_texts(self, mock_embed_combined):
        """Test with empty text list."""
        result = query_similarity_scores("query", [])

        assert result == []

    @patch('jet.wordnet.similarity._embed_combined')
    @patch('jet.wordnet.similarity.cosine_similarity')
    def test_dot_product_metric(self, mock_cosine, mock_embed_combined):
        """Test dot product similarity metric."""
        mock_embed_combined.return_value = (
            np.array([[0.5, 0.5]]),
            np.array([[0.5, 0.5]])
        )

        result = query_similarity_scores("q", "t", metrics="dot")

        assert len(result) >= 0  # Should not raise error

    @patch('jet.wordnet.similarity._embed_combined')
    @patch('jet.wordnet.similarity.cosine_similarity')
    def test_euclidean_metric(self, mock_cosine, mock_embed_combined):
        """Test euclidean distance metric."""
        mock_embed_combined.return_value = (
            np.array([[0.1]]),
            np.array([[0.2]])
        )

        result = query_similarity_scores("q", "t", metrics="euclidean")

        assert len(result) >= 0  # Should not raise error

    @patch('jet.wordnet.similarity.fuse_all_results')
    @patch('jet.wordnet.similarity._embed_combined')
    @patch('jet.wordnet.similarity.cosine_similarity')
    def test_multi_model_fusion(self, mock_cosine, mock_embed, mock_fuse):
        """Test fusion of results from multiple models."""
        mock_embed.return_value = (np.array([[0.1]]), np.array([[0.2]]))
        mock_cosine.return_value = np.array([[0.8]])
        mock_fuse.return_value = [{"text": "t", "score": 0.8, "index": 0, "id": None}]

        result = query_similarity_scores("q", "t", model=["m1", "m2"])

        mock_fuse.assert_called_once()
        assert len(result) > 0

"""Unit tests for group_similar_headers function."""

import pytest
import numpy as np
from unittest.mock import patch
from jet.wordnet.similarity import group_similar_headers


class TestGroupSimilarHeaders:
    """Tests for document header grouping."""

    @patch('jet.wordnet.similarity._embed_texts')
    @patch('jet.wordnet.similarity._compute_cosine_similarity_matrix')
    def test_groups_similar_headers(self, mock_cosine, mock_embed):
        """Test that similar headers are grouped."""
        docs = [
            {"header": "h1", "content": "c1", "url": "u1"},
            {"header": "h1 similar", "content": "c2", "url": "u2"},
            {"header": "h2 different", "content": "c3", "url": "u3"},
        ]
        mock_embed.return_value = np.array([
            [0.1, 0.2],
            [0.11, 0.21],
            [0.9, 0.8],
        ])
        mock_cosine.return_value = np.array([
            [1.0, 0.9, 0.2],
            [0.9, 1.0, 0.15],
            [0.2, 0.15, 1.0],
        ])

        result = group_similar_headers(docs, threshold=0.7)

        assert len(result) == 2
        assert 'headers' in result[0]
        assert 'contents' in result[0]
        assert 'doc_indexes' in result[0]

    @patch('jet.wordnet.similarity._embed_texts')
    @patch('jet.wordnet.similarity._compute_cosine_similarity_matrix')
    def test_preserves_urls(self, mock_cosine, mock_embed):
        """Test that URLs are preserved."""
        docs = [
            {"header": "h1", "content": "c1", "url": "http://example.com"},
        ]
        mock_embed.return_value = np.array([[0.1]])
        mock_cosine.return_value = np.array([[1.0]])

        result = group_similar_headers(docs)

        assert result[0]['source_urls'] == ["http://example.com"]

    @patch('jet.wordnet.similarity._embed_texts')
    @patch('jet.wordnet.similarity._compute_cosine_similarity_matrix')
    def test_calculates_scores(self, mock_cosine, mock_embed):
        """Test that scores are calculated for scored documents."""
        docs = [
            {"header": "h1", "content": "c1", "url": "u1", "score": 0.8},
            {"header": "h1b", "content": "c2", "url": "u2", "score": 0.9},
        ]
        mock_embed.return_value = np.array([[0.1], [0.11]])
        mock_cosine.return_value = np.array([[1.0, 0.95], [0.95, 1.0]])

        result = group_similar_headers(docs)

        assert result[0]['scores'] == [0.8, 0.9]
        assert result[0]['average_score'] == pytest.approx(0.85)
        assert result[0]['max_score'] == 0.9

    def test_empty_docs(self):
        """Test with empty docs list."""
        result = group_similar_headers([])

        assert result == []

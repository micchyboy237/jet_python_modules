"""Unit tests for _embed_combined function."""

import pytest
import numpy as np
from unittest.mock import patch
from jet.wordnet.similarity import _embed_combined


class TestEmbedCombined:
    """Tests for combined query/document embedding."""

    @patch('jet.wordnet.similarity._embed_texts')
    def test_single_query_multiple_docs(self, mock_embed_texts):
        """Test combining single query with multiple docs."""
        # Mock returns 4 embeddings (1 query + 3 docs)
        mock_embed_texts.return_value = np.array([
            [0.1, 0.2],  # query
            [0.3, 0.4],  # doc1
            [0.5, 0.6],  # doc2
            [0.7, 0.8],  # doc3
        ])

        query_embs, doc_embs = _embed_combined(
            query="test query",
            docs=["doc1", "doc2", "doc3"]
        )

        assert query_embs.shape == (1, 2)
        assert doc_embs.shape == (3, 2)
        assert np.array_equal(query_embs[0], [0.1, 0.2])

    @patch('jet.wordnet.similarity._embed_texts')
    def test_multiple_queries(self, mock_embed_texts):
        """Test combining multiple queries with docs."""
        mock_embed_texts.return_value = np.array([
            [0.1, 0.2],  # query1
            [0.3, 0.4],  # query2
            [0.5, 0.6],  # doc1
            [0.7, 0.8],  # doc2
        ])

        query_embs, doc_embs = _embed_combined(
            query=["q1", "q2"],
            docs=["doc1", "doc2"]
        )

        assert query_embs.shape == (2, 2)
        assert doc_embs.shape == (2, 2)

    @patch('jet.wordnet.similarity._embed_texts')
    def test_query_prefix_applied(self, mock_embed_texts):
        """Test that query prefix is applied."""
        mock_embed_texts.return_value = np.array([[0.1]])

        _embed_combined(
            query="test",
            docs=[],
            query_prefix="query: "
        )

        # Check that prefix was added
        call_args = mock_embed_texts.call_args[1]['texts']
        assert call_args[0] == "query: test"

    @patch('jet.wordnet.similarity._embed_texts')
    def test_doc_prefix_applied(self, mock_embed_texts):
        """Test that document prefix is applied."""
        mock_embed_texts.return_value = np.array([[0.1], [0.2]])

        _embed_combined(
            query="",
            docs=["doc1"],
            doc_prefix="passage: "
        )

        call_args = mock_embed_texts.call_args[1]['texts']
        # First is empty query, second is prefixed doc
        assert call_args[1] == "passage: doc1"

    @patch('jet.wordnet.similarity._embed_texts')
    def test_empty_docs(self, mock_embed_texts):
        """Test with empty docs list."""
        mock_embed_texts.return_value = np.array([[0.1]])

        query_embs, doc_embs = _embed_combined(
            query="test",
            docs=[]
        )

        assert query_embs.shape == (1, 1)
        assert doc_embs.shape == (0, 1)

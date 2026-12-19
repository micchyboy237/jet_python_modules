"""Unit tests for _embed_texts function."""

import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from jet.wordnet.similarity import _embed_texts


class TestEmbedTexts:
    """Tests for batch text embedding."""

    @patch('jet.wordnet.similarity.embed_batch')
    def test_embed_single_text(self, mock_embed_batch):
        """Test embedding a single text."""
        mock_embed_batch.return_value = np.array([[0.1, 0.2, 0.3]])

        result = _embed_texts(["test"], model_name="nomic-v2-moe")

        assert isinstance(result, np.ndarray)
        assert result.shape == (1, 3)
        mock_embed_batch.assert_called_once()

    @patch('jet.wordnet.similarity.embed_batch')
    def test_embed_multiple_texts(self, mock_embed_batch):
        """Test embedding multiple texts."""
        mock_embed_batch.return_value = np.array([
            [0.1, 0.2],
            [0.3, 0.4],
            [0.5, 0.6]
        ])

        result = _embed_texts(["text1", "text2", "text3"])

        assert result.shape == (3, 2)

    @patch('jet.wordnet.similarity.embed_batch')
    def test_empty_text_list(self, mock_embed_batch):
        """Test embedding empty list returns empty array."""
        result = _embed_texts([])

        assert isinstance(result, np.ndarray)
        assert result.size == 0
        mock_embed_batch.assert_not_called()

    @patch('jet.wordnet.similarity.embed_batch')
    def test_return_format_list_converted_to_numpy(self, mock_embed_batch):
        """Test that list format is converted to numpy."""
        mock_embed_batch.return_value = [[0.1, 0.2]]

        result = _embed_texts(["test"], return_format="list")

        assert isinstance(result, np.ndarray)

    @patch('jet.wordnet.similarity.embed_batch')
    def test_batch_size_passed_through(self, mock_embed_batch):
        """Test that batch_size parameter is passed correctly."""
        mock_embed_batch.return_value = np.array([[0.1]])

        _embed_texts(["test"], batch_size=64)

        call_kwargs = mock_embed_batch.call_args[1]
        assert call_kwargs['batch_size'] == 64

    @patch('jet.wordnet.similarity.embed_batch')
    def test_show_progress_passed_through(self, mock_embed_batch):
        """Test that show_progress parameter is passed correctly."""
        mock_embed_batch.return_value = np.array([[0.1]])

        _embed_texts(["test"], show_progress=True)

        call_kwargs = mock_embed_batch.call_args[1]
        assert call_kwargs['show_progress'] is True

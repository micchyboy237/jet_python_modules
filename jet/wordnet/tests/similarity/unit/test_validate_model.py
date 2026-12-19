"""Unit tests for _validate_model function."""

import pytest
from unittest.mock import patch, MagicMock
from jet.wordnet.similarity import _validate_model, DEFAULT_EMBED_MODEL


class TestValidateModel:
    """Tests for model validation."""

    def test_valid_model_returns_same(self):
        """Test that valid model name is returned unchanged."""
        with patch('jet.wordnet.similarity._get_available_models') as mock_models:
            mock_models.return_value = ["nomic-v2-moe", "all-minilm-l12"]
            result = _validate_model("nomic-v2-moe")
            assert result == "nomic-v2-moe"

    def test_invalid_model_falls_back_to_default(self, capsys):
        """Test that invalid model falls back to default."""
        with patch('jet.wordnet.similarity._get_available_models') as mock_models:
            mock_models.return_value = ["nomic-v2-moe"]
            result = _validate_model("invalid-model")
            assert result == DEFAULT_EMBED_MODEL
            captured = capsys.readouterr()
            assert "Warning" in captured.out

    def test_empty_model_list_falls_back(self, capsys):
        """Test fallback when no models available."""
        with patch('jet.wordnet.similarity._get_available_models') as mock_models:
            mock_models.return_value = []
            result = _validate_model("any-model")
            assert result == DEFAULT_EMBED_MODEL

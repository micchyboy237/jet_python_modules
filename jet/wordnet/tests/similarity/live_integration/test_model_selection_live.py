"""Live integration tests for model selection."""

import pytest
from jet.wordnet.similarity import sentence_similarity, _validate_model


@pytest.mark.integration
class TestModelSelectionLive:
    """Live tests for model selection."""

    def test_nomic_v2_moe(self):
        """Test nomic-v2-moe model."""
        scores = sentence_similarity("test1", "test2", model_name="nomic-v2-moe")

        assert len(scores) == 1
        assert 0 <= scores[0] <= 1

    def test_all_minilm_l12(self):
        """Test all-minilm-l12 model."""
        scores = sentence_similarity("test1", "test2", model_name="all-minilm-l12")

        assert len(scores) == 1
        assert 0 <= scores[0] <= 1

    def test_model_validation(self):
        """Test model validation with live server."""
        # This will fall back to default if model doesn't exist
        model = _validate_model("nonexistent-model")

        # Should return a valid model
        assert isinstance(model, str)
        assert len(model) > 0

    def test_multiple_models_consistency(self):
        """Test that different models give consistent relative rankings."""
        texts = [
            "Python programming",
            "Java programming",
            "Cooking recipes",
        ]
        query = "coding"

        scores_nomic = sentence_similarity(query, texts, model_name="nomic-v2-moe")
        scores_minilm = sentence_similarity(query, texts, model_name="all-minilm-l12")

        # Both should rank programming higher than cooking
        assert scores_nomic[0] > scores_nomic[2]
        assert scores_minilm[0] > scores_minilm[2]

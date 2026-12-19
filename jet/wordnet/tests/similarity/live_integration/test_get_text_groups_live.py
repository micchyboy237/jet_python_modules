"""Live integration tests for get_text_groups."""

import pytest
from jet.wordnet.similarity import get_text_groups


@pytest.mark.integration
class TestGetTextGroupsLive:
    """Live tests for text grouping."""

    def test_groups_similar_texts(self):
        """Test that similar texts are grouped."""
        texts = [
            "Python is great",
            "Python is awesome",
            "Java is different",
        ]

        groups = get_text_groups(texts, threshold=0.7)

        # Should have at least 2 groups
        assert len(groups) >= 2

        # Check that all texts are in some group
        all_grouped = [text for group in groups for text in group]
        assert set(all_grouped) == set(texts)

    def test_different_thresholds(self, sample_texts):
        """Test different threshold values."""
        groups_loose = get_text_groups(sample_texts, threshold=0.5)
        groups_strict = get_text_groups(sample_texts, threshold=0.9)

        # Stricter threshold should create more groups
        assert len(groups_strict) >= len(groups_loose)

    def test_all_dissimilar(self, dissimilar_text_pair):
        """Test with dissimilar texts."""
        text1, text2 = dissimilar_text_pair

        groups = get_text_groups([text1, text2], threshold=0.7)

        # Should be in separate groups
        assert len(groups) == 2

    def test_different_models(self):
        """Test with different embedding models."""
        texts = ["test1", "test2"]

        groups_nomic = get_text_groups(texts, model_name="nomic-v2-moe")
        groups_minilm = get_text_groups(texts, model_name="all-minilm-l12")

        assert len(groups_nomic) > 0
        assert len(groups_minilm) > 0

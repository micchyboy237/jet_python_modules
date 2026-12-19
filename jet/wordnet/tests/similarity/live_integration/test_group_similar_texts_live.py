"""Live integration tests for group_similar_texts."""

import pytest
from jet.wordnet.similarity import group_similar_texts


@pytest.mark.integration
class TestGroupSimilarTextsLive:
    """Live tests for text clustering with labels."""

    def test_creates_labeled_clusters(self):
        """Test that labeled clusters are created."""
        texts = [
            "Python tutorial",
            "Python guide",
            "JavaScript tutorial",
        ]

        clusters = group_similar_texts(texts, threshold=0.7)

        assert len(clusters) > 0
        for cluster in clusters:
            assert 'label' in cluster
            assert 'texts' in cluster
            assert isinstance(cluster['label'], int)

    def test_all_texts_assigned(self, sample_texts):
        """Test that all texts are assigned to clusters."""
        clusters = group_similar_texts(sample_texts, threshold=0.7)

        all_texts = [text for cluster in clusters for text in cluster['texts']]
        assert set(all_texts) == set(sample_texts)

    def test_different_thresholds(self):
        """Test different threshold values."""
        texts = ["text1", "text2", "text3"]

        clusters_loose = group_similar_texts(texts, threshold=0.5)
        clusters_strict = group_similar_texts(texts, threshold=0.9)

        # Different thresholds may create different clusterings
        assert len(clusters_loose) > 0
        assert len(clusters_strict) > 0

    def test_with_precomputed_embeddings(self):
        """Test with precomputed embeddings."""
        import numpy as np

        texts = ["test1", "test2"]
        embeddings = np.array([[0.1, 0.2], [0.3, 0.4]])

        clusters = group_similar_texts(texts, embeddings=embeddings)

        assert len(clusters) > 0

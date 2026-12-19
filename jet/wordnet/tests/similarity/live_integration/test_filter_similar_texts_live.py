"""Live integration tests for filter_similar_texts."""

import pytest
from jet.wordnet.similarity import filter_similar_texts


@pytest.mark.integration
class TestFilterSimilarTextsLive:
    """Live tests for filtering similar texts."""

    def test_removes_duplicates(self):
        """Test that duplicate-like texts are removed."""
        texts = [
            "Python programming language",
            "Python is a programming language",
            "Completely different topic",
        ]

        filtered = filter_similar_texts(texts, threshold=0.8)

        # Should have fewer texts than original
        assert len(filtered) < len(texts)
        assert len(filtered) >= 1

    def test_keeps_unique_texts(self):
        """Test that unique texts are kept."""
        texts = [
            "First unique text",
            "Second unique text",
            "Third unique text",
        ]

        filtered = filter_similar_texts(texts, threshold=0.9)

        # All should be kept if they're different enough
        assert len(filtered) >= 2

    def test_different_thresholds(self):
        """Test different threshold values."""
        texts = [
            "Similar text A",
            "Similar text B",
            "Different text C",
        ]

        filtered_loose = filter_similar_texts(texts, threshold=0.5)
        filtered_strict = filter_similar_texts(texts, threshold=0.9)

        # Stricter threshold should keep more texts
        assert len(filtered_strict) >= len(filtered_loose)

    def test_preserves_order(self):
        """Test that order is preserved (first of each group)."""
        texts = [
            "Original",
            "Duplicate 1",
            "Duplicate 2",
        ]

        filtered = filter_similar_texts(texts, threshold=0.7)

        # First should be preserved
        assert filtered[0] == "Original"

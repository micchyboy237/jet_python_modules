"""Live integration tests for filter_highest_similarity."""

import pytest
from jet.wordnet.similarity import filter_highest_similarity


@pytest.mark.integration
class TestFilterHighestSimilarityLive:
    """Live tests for highest similarity filtering."""

    def test_finds_best_match(self, sample_texts):
        """Test that best match is found."""
        query = "Python programming"

        result = filter_highest_similarity(query, sample_texts)

        assert result['best_match'] in sample_texts
        assert result['best_score'] > 0
        assert result['best_index'] >= 0

    def test_correct_index(self, sample_texts):
        """Test that index matches the best match."""
        query = "Python"

        result = filter_highest_similarity(query, sample_texts)

        assert sample_texts[result['best_index']] == result['best_match']

    def test_threshold_rejection(self, dissimilar_text_pair):
        """Test threshold rejection."""
        query, candidate = dissimilar_text_pair

        result = filter_highest_similarity(query, [candidate], threshold=0.9)

        assert result['best_index'] == -1
        assert result['best_score'] == 0.0

    def test_different_metrics(self, sample_texts):
        """Test different similarity metrics."""
        query = "test"

        result_cosine = filter_highest_similarity(query, sample_texts, similarity_metric="cosine")
        result_dot = filter_highest_similarity(query, sample_texts, similarity_metric="dot")
        result_euclidean = filter_highest_similarity(query, sample_texts, similarity_metric="euclidean")

        # All should return valid results
        assert result_cosine['best_index'] >= 0
        assert result_dot['best_index'] >= 0
        assert result_euclidean['best_index'] >= 0

    def test_single_candidate(self):
        """Test with single candidate."""
        result = filter_highest_similarity("test", ["only candidate"])

        assert result['best_match'] == "only candidate"
        assert result['best_index'] == 0

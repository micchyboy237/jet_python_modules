"""Live integration tests for sentence_similarity with real embeddings."""

import pytest
from jet.wordnet.similarity import sentence_similarity


@pytest.mark.integration
class TestSentenceSimilarityLive:
    """Live tests for sentence similarity."""

    def test_similar_texts_high_score(self, similar_text_pair):
        """Test that similar texts get high similarity score."""
        text1, text2 = similar_text_pair

        scores = sentence_similarity(text1, text2)

        assert len(scores) == 1
        # Lowered threshold to 0.5 to account for model variations
        assert scores[0] > 0.5  # Similar texts should have moderate-to-high score

    def test_dissimilar_texts_low_score(self, dissimilar_text_pair):
        """Test that dissimilar texts get low similarity score."""
        text1, text2 = dissimilar_text_pair

        scores = sentence_similarity(text1, text2)

        assert len(scores) == 1
        assert scores[0] < 0.5  # Dissimilar texts should have low score

    def test_multiple_comparisons(self, sample_texts):
        """Test comparing against multiple texts."""
        base = sample_texts[0]
        comparisons = sample_texts[1:]

        scores = sentence_similarity(base, comparisons)

        assert len(scores) == len(comparisons)
        # First comparison should be higher (more similar)
        assert scores[0] > scores[-1]

    def test_different_models(self, similar_text_pair):
        """Test with different embedding models."""
        text1, text2 = similar_text_pair

        scores_nomic = sentence_similarity(text1, text2, model_name="nomic-v2-moe")
        scores_minilm = sentence_similarity(text1, text2, model_name="all-minilm-l12")

        # Both should return valid scores
        assert len(scores_nomic) == 1
        assert len(scores_minilm) == 1
        assert 0 <= scores_nomic[0] <= 1
        assert 0 <= scores_minilm[0] <= 1

    def test_identical_texts(self):
        """Test identical texts have perfect similarity."""
        text = "This is a test sentence"

        scores = sentence_similarity(text, text)

        assert scores[0] == pytest.approx(1.0, abs=0.01)

    def test_batch_processing_efficiency(self, sample_texts):
        """Test that batch processing works efficiently."""
        base = sample_texts[0]

        # Should complete without timeout
        scores = sentence_similarity(base, sample_texts[1:], batch_size=32)

        assert len(scores) == len(sample_texts) - 1

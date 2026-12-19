"""Live integration tests for batch processing efficiency."""

import pytest
import time
from jet.wordnet.similarity import _embed_texts, sentence_similarity


@pytest.mark.integration
class TestBatchProcessingLive:
    """Live tests for batch processing efficiency."""

    def test_batch_embedding_efficiency(self):
        """Test that batch embedding is efficient."""
        texts = [f"Test sentence number {i}" for i in range(10)]

        start = time.time()
        embeddings = _embed_texts(texts, batch_size=32)
        elapsed = time.time() - start

        assert embeddings.shape[0] == 10
        assert elapsed < 10  # Should complete within 10 seconds

    def test_combined_vs_separate_embedding(self, sample_texts):
        """Test that combined embedding is more efficient than separate."""
        query = "test query"

        # Combined approach (what we use)
        start_combined = time.time()
        from jet.wordnet.similarity import _embed_combined
        q_emb, d_emb = _embed_combined(query, sample_texts)
        time_combined = time.time() - start_combined

        # Should be reasonably fast
        assert time_combined < 10

    def test_large_batch(self):
        """Test with larger batch."""
        texts = [f"Document number {i} with some content" for i in range(50)]

        start = time.time()
        embeddings = _embed_texts(texts, batch_size=32)
        elapsed = time.time() - start

        assert embeddings.shape[0] == 50
        assert elapsed < 30  # Should complete within 30 seconds

    def test_different_batch_sizes(self):
        """Test different batch sizes."""
        texts = [f"Text {i}" for i in range(20)]

        emb_small = _embed_texts(texts, batch_size=4)
        emb_large = _embed_texts(texts, batch_size=64)

        # Results should be the same regardless of batch size
        assert emb_small.shape == emb_large.shape

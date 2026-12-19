"""Live integration tests for find_most_similar_texts."""

import pytest
from jet.wordnet.similarity import find_most_similar_texts


@pytest.mark.integration
class TestFindMostSimilarTextsLive:
    """Live tests for finding most similar texts."""

    def test_finds_similar_for_each_text(self, sample_texts):
        """Test that similar texts are found for each input."""
        def embed_fn(texts):
            from jet.wordnet.similarity import _embed_texts
            return _embed_texts(texts).tolist()

        results = find_most_similar_texts(sample_texts, embed_fn, threshold=0.5)

        assert len(results) == len(sample_texts)
        for text, sims in results.items():
            assert text in sample_texts
            assert isinstance(sims, list)

    def test_respects_threshold(self):
        """Test that threshold is respected."""
        texts = ["test1", "test2", "test3"]

        def embed_fn(texts):
            from jet.wordnet.similarity import _embed_texts
            return _embed_texts(texts).tolist()

        results = find_most_similar_texts(texts, embed_fn, threshold=0.8)

        for text, sims in results.items():
            for sim in sims:
                assert sim['score'] >= 0.8

    def test_result_structure(self):
        """Test result structure."""
        texts = ["t1", "t2"]

        def embed_fn(texts):
            from jet.wordnet.similarity import _embed_texts
            return _embed_texts(texts).tolist()

        results = find_most_similar_texts(texts, embed_fn)

        for text, sims in results.items():
            for sim in sims:
                assert 'text' in sim
                assert 'score' in sim

    def test_num_decimal_rounding(self):
        """Test decimal rounding."""
        texts = ["t1", "t2"]

        def embed_fn(texts):
            from jet.wordnet.similarity import _embed_texts
            return _embed_texts(texts).tolist()

        results = find_most_similar_texts(texts, embed_fn, num_decimal=2)

        for sims in results.values():
            for sim in sims:
                score_str = str(sim['score'])
                if '.' in score_str:
                    decimals = len(score_str.split('.')[1])
                    assert decimals <= 2

"""Unit tests for fuse_all_results function."""

import pytest
from jet.wordnet.similarity import fuse_all_results


class TestFuseAllResults:
    """Tests for result fusion strategies."""

    def test_average_fusion(self):
        """Test average fusion method."""
        results = [
            {
                "model": "m1",
                "results": [
                    {"text": "t1", "score": 0.8, "index": 0, "id": None},
                    {"text": "t2", "score": 0.6, "index": 1, "id": None},
                ],
            },
            {
                "model": "m2",
                "results": [
                    {"text": "t1", "score": 0.9, "index": 0, "id": None},
                    {"text": "t2", "score": 0.7, "index": 1, "id": None},
                ],
            },
        ]

        fused = fuse_all_results(results, method="average")

        assert len(fused) == 2
        # t1: (0.8 + 0.9) / 2 = 0.85
        assert fused[0]["score"] == pytest.approx(0.85)
        # t2: (0.6 + 0.7) / 2 = 0.65
        assert fused[1]["score"] == pytest.approx(0.65)

    def test_max_fusion(self):
        """Test max fusion method."""
        results = [
            {
                "model": "m1",
                "results": [
                    {"text": "t1", "score": 0.8, "index": 0, "id": None},
                ],
            },
            {
                "model": "m2",
                "results": [
                    {"text": "t1", "score": 0.9, "index": 0, "id": None},
                ],
            },
        ]

        fused = fuse_all_results(results, method="max")

        assert fused[0]["score"] == 0.9

    def test_min_fusion(self):
        """Test min fusion method."""
        results = [
            {
                "model": "m1",
                "results": [
                    {"text": "t1", "score": 0.8, "index": 0, "id": None},
                ],
            },
            {
                "model": "m2",
                "results": [
                    {"text": "t1", "score": 0.9, "index": 0, "id": None},
                ],
            },
        ]

        fused = fuse_all_results(results, method="min")

        assert fused[0]["score"] == 0.8

    def test_sorted_by_score(self):
        """Test that results are sorted by score descending."""
        results = [
            {
                "model": "m1",
                "results": [
                    {"text": "low", "score": 0.5, "index": 1, "id": None},
                    {"text": "high", "score": 0.9, "index": 0, "id": None},
                ],
            },
        ]

        fused = fuse_all_results(results)

        assert fused[0]["text"] == "high"
        assert fused[1]["text"] == "low"

    def test_invalid_method_raises_error(self):
        """Test that invalid fusion method raises ValueError."""
        results = [{"model": "m1", "results": []}]

        with pytest.raises(ValueError, match="Unknown fusion method"):
            fuse_all_results(results, method="invalid")

    def test_empty_results(self):
        """Test with empty results."""
        fused = fuse_all_results([])

        assert fused == []

    def test_preserves_metadata(self):
        """Test that index and id are preserved."""
        results = [
            {
                "model": "m1",
                "results": [
                    {"text": "t1", "score": 0.8, "index": 5, "id": "doc123"},
                ],
            },
        ]

        fused = fuse_all_results(results)

        assert fused[0]["index"] == 5
        assert fused[0]["id"] == "doc123"

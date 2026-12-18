"""Tests for _has_any_subspan helper function."""

from jet.wordnet.ngram_cooccurrence import _has_any_subspan


class TestHasAnySubspan:
    """Test suite for _has_any_subspan function."""

    def test_no_subspans(self):
        """Test tuple with no subspan relationships."""
        ngrams = (("hello",), ("world",), ("test",))
        assert _has_any_subspan(ngrams) is False

    def test_has_subspan_pair(self):
        """Test tuple with one subspan pair."""
        ngrams = (("hello",), ("hello", "world"))
        assert _has_any_subspan(ngrams) is True

    def test_multiple_subspans(self):
        """Test tuple with multiple subspan relationships."""
        ngrams = (("hello",), ("world",), ("hello", "world"))
        assert _has_any_subspan(ngrams) is True

    def test_all_independent(self):
        """Test all n-grams are independent."""
        ngrams = (("quick", "brown"), ("lazy", "dog"), ("fast", "cat"))
        assert _has_any_subspan(ngrams) is False

    def test_chain_subspans(self):
        """Test chain of subspans."""
        ngrams = (("a",), ("a", "b"), ("a", "b", "c"))
        assert _has_any_subspan(ngrams) is True

    def test_single_ngram(self):
        """Test with single n-gram (no pairs to check)."""
        ngrams = (("hello", "world"),)
        assert _has_any_subspan(ngrams) is False

    def test_empty_tuple(self):
        """Test with empty tuple."""
        ngrams = ()
        assert _has_any_subspan(ngrams) is False

    def test_duplicate_ngrams(self):
        """Test with duplicate n-grams."""
        ngrams = (("hello",), ("hello",))
        # Identical n-grams are subspans of each other
        assert _has_any_subspan(ngrams) is True

    def test_complex_no_subspan(self):
        """Test complex case with no subspans."""
        ngrams = (
            ("the", "quick"),
            ("brown", "fox"),
            ("jumps", "over"),
            ("lazy", "dog"),
        )
        assert _has_any_subspan(ngrams) is False

    def test_one_subspan_in_large_set(self):
        """Test one subspan in a large set of n-grams."""
        ngrams = (
            ("a",),
            ("b",),
            ("c",),
            ("d",),
            ("a", "b"),  # This is a subspan
        )
        assert _has_any_subspan(ngrams) is True

    def test_overlapping_but_not_subspan(self):
        """Test overlapping n-grams that aren't subspans."""
        ngrams = (("hello", "world"), ("world", "test"))
        # These overlap but neither is a subspan of the other
        assert _has_any_subspan(ngrams) is False

    def test_three_way_check(self):
        """Test that all pairs are checked in triple."""
        ngrams = (("a",), ("b",), ("a", "b"))
        assert _has_any_subspan(ngrams) is True

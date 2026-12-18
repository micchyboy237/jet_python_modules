"""Tests for _is_subspan helper function."""

from jet.wordnet.ngram_cooccurrence import _is_subspan


class TestIsSubspan:
    """Test suite for _is_subspan function."""

    def test_identical_ngrams(self):
        """Test identical n-grams."""
        a = ("hello", "world")
        b = ("hello", "world")
        assert _is_subspan(a, b) is True

    def test_exact_subspan(self):
        """Test exact subspan relationship."""
        a = ("hello",)
        b = ("hello", "world")
        assert _is_subspan(a, b) is True

    def test_subspan_at_start(self):
        """Test subspan at the start."""
        a = ("quick", "brown")
        b = ("quick", "brown", "fox")
        assert _is_subspan(a, b) is True

    def test_subspan_at_end(self):
        """Test subspan at the end."""
        a = ("brown", "fox")
        b = ("quick", "brown", "fox")
        assert _is_subspan(a, b) is True

    def test_subspan_in_middle(self):
        """Test subspan in the middle."""
        a = ("brown",)
        b = ("quick", "brown", "fox")
        assert _is_subspan(a, b) is True

    def test_not_subspan_different_tokens(self):
        """Test n-grams with different tokens."""
        a = ("hello",)
        b = ("world",)
        assert _is_subspan(a, b) is False

    def test_not_subspan_partial_match(self):
        """Test partial match that's not contiguous."""
        a = ("hello", "fox")
        b = ("hello", "brown", "fox")
        assert _is_subspan(a, b) is False

    def test_longer_first_argument(self):
        """Test when first argument is longer (should swap internally)."""
        a = ("quick", "brown", "fox")
        b = ("brown",)
        assert _is_subspan(a, b) is True

    def test_empty_ngram(self):
        """Test with empty n-gram."""
        a = ()
        b = ("hello", "world")
        assert _is_subspan(a, b) is True

    def test_both_empty(self):
        """Test with both empty n-grams."""
        a = ()
        b = ()
        assert _is_subspan(a, b) is True

    def test_single_token_subspan(self):
        """Test single token as subspan."""
        a = ("test",)
        b = ("this", "is", "a", "test")
        assert _is_subspan(a, b) is True

    def test_no_subspan_same_length(self):
        """Test same length but different content."""
        a = ("hello", "world")
        b = ("goodbye", "world")
        assert _is_subspan(a, b) is False

    def test_complex_subspan(self):
        """Test complex subspan scenario."""
        a = ("the", "quick")
        b = ("over", "the", "quick", "brown")
        assert _is_subspan(a, b) is True

    def test_trigram_subspan_in_quadgram(self):
        """Test trigram as subspan of quadgram."""
        a = ("quick", "brown", "fox")
        b = ("the", "quick", "brown", "fox")
        assert _is_subspan(a, b) is True

    def test_symmetric_property(self):
        """Test that subspan check works regardless of argument order."""
        a = ("hello",)
        b = ("hello", "world")

        # Both directions should return True
        assert _is_subspan(a, b) is True
        assert _is_subspan(b, a) is True

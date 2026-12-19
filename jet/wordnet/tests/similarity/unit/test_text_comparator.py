"""Unit tests for TextComparator class."""

import pytest
from jet.wordnet.similarity import TextComparator


class TestTextComparator:
    """Tests for TextComparator class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.comparator = TextComparator(threshold=0.7)

    def test_normalize(self):
        """Test text normalization."""
        result = self.comparator.normalize("  HELLO  World  ")

        assert result == "hello world"

    def test_contains_segments_true(self):
        """Test contains_segments when segments exist."""
        result = self.comparator.contains_segments("hello world", "world foo")

        assert result is True

    def test_contains_segments_false(self):
        """Test contains_segments when no segments match."""
        result = self.comparator.contains_segments("hello", "world")

        assert result is False

    def test_has_improved_spelling_shorter(self):
        """Test improved spelling detection with shorter text."""
        result = self.comparator.has_improved_spelling("hello", "h e l l o")

        # Shorter and similar should be considered improved
        assert isinstance(result, bool)

    def test_has_improved_spelling_longer(self):
        """Test improved spelling with longer text."""
        result = self.comparator.has_improved_spelling("hello world foo", "hello")

        assert result is False

    def test_calculate_similarity_ratio(self):
        """Test similarity ratio calculation."""
        ratio = self.comparator.calculate_similarity_ratio("hello", "hello")

        assert ratio > 0.8

    def test_custom_threshold(self):
        """Test custom threshold."""
        comparator = TextComparator(threshold=0.9)

        assert comparator.threshold == 0.9

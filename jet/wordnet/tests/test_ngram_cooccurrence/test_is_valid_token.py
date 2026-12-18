"""Tests for _is_valid_token helper function."""

from unittest.mock import Mock

from jet.wordnet.ngram_cooccurrence import _is_valid_token


class TestIsValidToken:
    """Test suite for _is_valid_token function."""

    def _create_mock_token(self, text: str, pos_: str) -> Mock:
        """Helper to create a mock token."""
        token = Mock()
        token.text = text
        token.pos_ = pos_
        return token

    def test_valid_noun(self):
        """Test valid noun token."""
        token = self._create_mock_token("hello", "NOUN")
        assert _is_valid_token(token) is True

    def test_valid_proper_noun(self):
        """Test valid proper noun token."""
        token = self._create_mock_token("John", "PROPN")
        assert _is_valid_token(token) is True

    def test_valid_verb(self):
        """Test valid verb token."""
        token = self._create_mock_token("run", "VERB")
        assert _is_valid_token(token) is True

    def test_valid_adjective(self):
        """Test valid adjective token."""
        token = self._create_mock_token("quick", "ADJ")
        assert _is_valid_token(token) is True

    def test_invalid_pos_adverb(self):
        """Test that adverb is rejected (not in allowed POS)."""
        token = self._create_mock_token("quickly", "ADV")
        assert _is_valid_token(token) is False

    def test_invalid_pos_det(self):
        """Test invalid POS tag (determiner)."""
        token = self._create_mock_token("the", "DET")
        assert _is_valid_token(token) is False

    def test_invalid_pos_prep(self):
        """Test invalid POS tag (preposition)."""
        token = self._create_mock_token("in", "ADP")
        assert _is_valid_token(token) is False

    def test_invalid_pos_punct(self):
        """Test invalid POS tag (punctuation)."""
        token = self._create_mock_token(".", "PUNCT")
        assert _is_valid_token(token) is False

    def test_simple_word_valid(self):
        """Test simple alphabetic word."""
        token = self._create_mock_token("hello", "NOUN")
        assert _is_valid_token(token) is True

    def test_dashed_word_valid(self):
        """Test word with dashes between letters."""
        token = self._create_mock_token("well-known", "ADJ")
        assert _is_valid_token(token) is True

    def test_multiple_dashes_valid(self):
        """Test word with multiple dashes."""
        token = self._create_mock_token("state-of-the-art", "ADJ")
        assert _is_valid_token(token) is True

    def test_numbers_rejected(self):
        """Test that numbers are rejected."""
        token = self._create_mock_token("hello123", "NOUN")
        assert _is_valid_token(token) is False

    def test_special_characters_rejected(self):
        """Test special characters are rejected."""
        token = self._create_mock_token("hello@", "NOUN")
        assert _is_valid_token(token) is False

    def test_spaces_in_token_rejected(self):
        """Test tokens with spaces are rejected."""
        token = self._create_mock_token("hello world", "NOUN")
        assert _is_valid_token(token) is False

    def test_leading_dash_rejected(self):
        """Test token starting with dash is rejected."""
        token = self._create_mock_token("-hello", "NOUN")
        assert _is_valid_token(token) is False

    def test_trailing_dash_rejected(self):
        """Test token ending with dash is rejected."""
        token = self._create_mock_token("hello-", "NOUN")
        assert _is_valid_token(token) is False

    def test_double_dash_rejected(self):
        """Test token with consecutive dashes is rejected."""
        token = self._create_mock_token("hello--world", "NOUN")
        assert _is_valid_token(token) is False

    def test_uppercase_valid(self):
        """Test uppercase tokens are accepted."""
        token = self._create_mock_token("HELLO", "NOUN")
        assert _is_valid_token(token) is True

    def test_mixed_case_valid(self):
        """Test mixed case tokens are accepted."""
        token = self._create_mock_token("HelloWorld", "NOUN")
        assert _is_valid_token(token) is True

    def test_mixed_case_with_dashes_valid(self):
        """Test mixed case with dashes."""
        token = self._create_mock_token("Well-Known", "ADJ")
        assert _is_valid_token(token) is True

    def test_empty_string(self):
        """Test empty string token."""
        token = self._create_mock_token("", "NOUN")
        result = _is_valid_token(token)
        assert result is False

    def test_single_letter_valid(self):
        """Test single letter token."""
        token = self._create_mock_token("a", "NOUN")
        assert _is_valid_token(token) is True

    def test_allowed_pos_set_complete(self):
        """Test that all currently allowed POS tags work."""
        allowed_pos = {"NOUN", "PROPN", "VERB", "ADJ"}

        for pos in allowed_pos:
            token = self._create_mock_token("test", pos)
            assert _is_valid_token(token) is True, f"POS {pos} should be allowed"

    def test_disallowed_pos_tags(self):
        """Test that disallowed POS tags are rejected."""
        disallowed_pos = {"ADV", "DET", "ADP", "PRON", "AUX", "PUNCT"}

        for pos in disallowed_pos:
            token = self._create_mock_token("test", pos)
            assert _is_valid_token(token) is False, f"POS {pos} should be disallowed"

    def test_non_ascii_characters_rejected(self):
        """Test non-ASCII characters are rejected."""
        token = self._create_mock_token("café", "NOUN")
        assert _is_valid_token(token) is False

    def test_underscore_rejected(self):
        """Test underscore is rejected."""
        token = self._create_mock_token("hello_world", "NOUN")
        assert _is_valid_token(token) is False

import numpy as np
import spacy
from sklearn.feature_extraction.text import CountVectorizer


class EntityFreeVectorizer(CountVectorizer):
    """Extracts nouns and proper nouns (excluding named entities) from text using SpaCy.

    This vectorizer filters out stop words, single-character tokens, and any tokens
    that are part of named entities, keeping only meaningful noun lemmas.

    Parameters
    ----------
    nlp : spacy.Language or str, default "en_core_web_sm"
        A Spacy pipeline or its name.
    min_df : int, default 2
        Minimum document frequency for terms.
    max_df : float, default 0.95
        Maximum document frequency for terms (as proportion).
    """

    def __init__(
        self,
        nlp="en_core_web_sm",
        *,
        input="content",
        encoding="utf-8",
        decode_error="strict",
        strip_accents=None,
        lowercase=True,
        preprocessor=None,
        tokenizer=None,
        stop_words=None,
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=(1, 1),
        analyzer="word",
        max_df=0.95,
        min_df=2,
        max_features=None,
        vocabulary=None,
        binary=False,
        dtype=np.int64,
    ):
        self.nlp = nlp
        if isinstance(nlp, str):
            self._nlp = spacy.load(nlp)
        else:
            self._nlp = nlp
        super().__init__(
            input=input,
            encoding=encoding,
            decode_error=decode_error,
            strip_accents=strip_accents,
            lowercase=lowercase,
            preprocessor=preprocessor,
            tokenizer=tokenizer,
            stop_words=stop_words,
            token_pattern=token_pattern,
            ngram_range=ngram_range,
            analyzer=analyzer,
            max_df=max_df,
            min_df=min_df,
            max_features=max_features,
            vocabulary=vocabulary,
            binary=binary,
            dtype=dtype,
        )

    def entity_free_tokenize(self, text: str) -> list[str]:
        """Tokenizes text keeping only Nouns (and proper nouns if not entities)."""
        doc = self._nlp(text)
        return [
            token.lemma_.lower()
            for token in doc
            if token.pos_ in ["NOUN", "PROPN"]
            and not token.ent_type_
            and not token.is_stop
            and len(token) > 1
        ]

    def build_tokenizer(self):
        return self.entity_free_tokenize

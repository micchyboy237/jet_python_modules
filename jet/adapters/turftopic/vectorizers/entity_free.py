from typing import List, Set

import numpy as np
import spacy
from sklearn.feature_extraction.text import CountVectorizer


class EntityFreeVectorizer(CountVectorizer):
    """Extracts meaningful tokens from text using SpaCy, with configurable filtering.

    This vectorizer allows keeping adjectives, verbs, and specific types of named entities,
    providing a richer vocabulary for topic modeling while still filtering out noise.

    Parameters
    ----------
    nlp : spacy.Language or str, default "en_core_web_sm"
        A Spacy pipeline or its name.
    include_pos : set of str, default {"NOUN", "PROPN", "ADJ", "VERB"}
        Parts of speech to include. Common choices: "NOUN", "PROPN", "ADJ", "VERB".
    exclude_ent_types : set of str, default {"PERSON", "GPE", "LOC", "DATE", "TIME", "PERCENT", "MONEY", "QUANTITY", "ORDINAL", "CARDINAL"}
        Named entity types to exclude. Keep empty set {} to include all entities.
        Common types to exclude: "PERSON", "GPE" (Geopolitical Entity), "DATE", etc.
        Keep "ORG", "PRODUCT", "EVENT", "WORK_OF_ART" if relevant to your topics.
    min_df : int, default 2
        Minimum document frequency for terms.
    max_df : float, default 0.95
        Maximum document frequency for terms (as proportion).
    """

    def __init__(
        self,
        nlp="en_core_web_sm",
        *,
        include_pos: Set[str] = None,
        exclude_ent_types: Set[str] = None,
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

        # Default POS tags to include: Nouns, Proper Nouns, Adjectives, and Verbs
        self.include_pos = include_pos or {"NOUN", "PROPN", "ADJ", "VERB"}

        # Default entity types to exclude: Common noise entities
        self.exclude_ent_types = exclude_ent_types or {
            "PERSON",
            "GPE",
            "LOC",
            "DATE",
            "TIME",
            "PERCENT",
            "MONEY",
            "QUANTITY",
            "ORDINAL",
            "CARDINAL",
        }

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

    def flexible_tokenize(self, text: str) -> List[str]:
        """Tokenizes text based on configured POS and Entity filters."""
        doc = self._nlp(text)
        tokens = []
        for token in doc:
            # Check if POS is included
            if token.pos_ not in self.include_pos:
                continue

            # Check if it's a stop word
            if token.is_stop:
                continue

            # Check length
            if len(token) < 2:
                continue

            # Check Named Entity exclusion
            # If token has an entity type AND that type is in the exclusion list, skip it
            if token.ent_type_ and token.ent_type_ in self.exclude_ent_types:
                continue

            tokens.append(token.lemma_.lower())

        return tokens

    def build_tokenizer(self):
        return self.flexible_tokenize

# jet_python_modules/jet/adapters/turftopic/examples/missav/config.py

from jet.adapters.turftopic.missav import get_missav_videos_by_code

print("--- Step 0: Prepare Corpus ---")
code = "ugss"
records = get_missav_videos_by_code(code=[code])
corpus = records
print(f"Corpus count: {len(corpus)}")

import spacy
from sklearn.feature_extraction.text import CountVectorizer

nlp_pos_filter = spacy.load("en_core_web_sm")


def noun_only_tokenizer(text):
    """Tokenizes text keeping only Nouns (and proper nouns if not entities)."""
    doc = nlp_pos_filter(text)
    return [
        token.lemma_.lower()
        for token in doc
        if token.pos_ in ["NOUN", "PROPN"]
        and not token.ent_type_
        and not token.is_stop
        and len(token) > 1
    ]


entity_free_vectorizer = CountVectorizer(
    tokenizer=noun_only_tokenizer, min_df=2, max_df=0.95
)

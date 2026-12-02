# jet_python_modules/jet/adapters/turftopic/examples/advanced/entity_free/keynmf_example.py
import spacy
from sklearn.feature_extraction.text import CountVectorizer

try:
    nlp_pos_filter = spacy.load("en_core_web_sm")
except OSError:
    raise OSError(
        "Please install en_core_web_sm: python -m spacy download en_core_web_sm"
    )


def noun_only_tokenizer(text):
    """Tokenizes text keeping only Nouns (and proper nouns if not entities)."""
    doc = nlp_pos_filter(text)
    return [
        token.lemma_.lower()
        for token in doc
        if token.pos_ in ["NOUN", "PROPN"]  # Keep only Nouns
        and not token.ent_type_  # Exclude Named Entities (ORG, PERSON, etc.)
        and not token.is_stop  # Exclude stop words
        and len(token) > 1  # Exclude single characters
    ]


entity_free_vectorizer = CountVectorizer(
    tokenizer=noun_only_tokenizer, min_df=2, max_df=0.95
)

from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG_ENTS
from turftopic import KeyNMF

encoder = LlamaCppEncoder()

model = KeyNMF(
    n_components=10,
    top_n=10,
    vectorizer=entity_free_vectorizer,
    encoder=encoder,
    random_state=42,
)

print("Fitting KeyNMF (Nouns Only, No Entities)...")
model.fit_transform(CORPUS_LG_ENTS)
model.print_topics(top_k=5)

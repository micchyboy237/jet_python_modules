# jet_python_modules/jet/adapters/turftopic/examples/advanced/entity_free/hierarchy_example.py
import spacy
from hdbscan import HDBSCAN
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG_ENTS
from sklearn.feature_extraction.text import CountVectorizer
from turftopic import ClusteringTopicModel, KeyNMF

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
        if token.pos_ in ["NOUN", "PROPN"]
        and not token.ent_type_
        and not token.is_stop
        and len(token) > 1
    ]


vectorizer = CountVectorizer(tokenizer=noun_only_tokenizer, min_df=2, max_df=0.95)
encoder = LlamaCppEncoder()

print("--- KeyNMF Top-Down Hierarchy (Nouns Only) ---")
model_keynmf = KeyNMF(
    n_components=2, top_n=10, vectorizer=vectorizer, encoder=encoder, random_state=42
)
model_keynmf.fit(CORPUS_LG_ENTS)

print("Root Topics:")
model_keynmf.print_topics(top_k=5)

model_keynmf.hierarchy.divide_children(n_subtopics=3)
print("\nAfter Division:")
print(model_keynmf.hierarchy)

print("\n--- Clustering Bottom-Up Hierarchy (Nouns Only) ---")
model_cluster = ClusteringTopicModel(
    n_reduce_to=5,
    vectorizer=vectorizer,
    encoder=encoder,
    clustering=HDBSCAN(
        min_cluster_size=2, metric="euclidean", cluster_selection_method="eom"
    ),
    random_state=42,
)
model_cluster.fit_predict(CORPUS_LG_ENTS)

if len(model_cluster.classes_) > 0:
    print("Final Topics:")
    model_cluster.print_topics(top_k=5)
    print("\nCluster Hierarchy:")
    print(model_cluster.hierarchy)
else:
    print("No clusters found.")

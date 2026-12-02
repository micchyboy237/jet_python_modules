from jet.adapters.turftopic.clustered_topics import LlamaCppEncoder
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.missav.config import corpus, entity_free_vectorizer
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
model.fit_transform(corpus)
model.print_topics(top_k=5)

"""Usage examples. Requires the caching changes and a running embedding server."""

import numpy as np
from jet.adapters.llama_cpp.embed_utils import embed, embed_batch, shutdown_embed_pool
from jet.adapters.llama_cpp.embeddings import LlamacppEmbedding
from jet.models.embeddings.cache import EmbeddingCache

docs = [
    "The giant panda is a bear species endemic to China.",
    "Python is a high-level programming language.",
    "Pandas eat bamboo and live in mountainous regions.",
]

# 1. Single query. The prefix is part of the cache key.
query_vec = embed("What is a giant panda?", prefix="search_query: ", use_cache=True)

# 2. Documents. The first run calls the server, later runs read the cache.
doc_vecs = embed(docs, prefix="search_document: ", use_cache=True)

# 3. Rank documents by cosine similarity.
scores = (doc_vecs @ query_vec) / (
    np.linalg.norm(doc_vecs, axis=1) * np.linalg.norm(query_vec)
)
for i in np.argsort(scores)[::-1]:
    print(f"{scores[i]:.3f}  {docs[i]}")

# 4. Partial hits and duplicates: only the new text is sent to the server.
#    embed_batch takes no prefix, so add it yourself.
texts = [f"search_document: {t}" for t in docs + ["Bears are mammals.", docs[0]]]
vecs = embed_batch(texts, use_cache=True, batch_size=16, show_progress=False)
print(vecs.shape)  # (5, dims), in input order

# 5. Class interface: set caching once, override per call.
embedder = LlamacppEmbedding(use_cache=True)
cached = embedder(docs)  # uses the cache
fresh = embedder(docs, use_cache=False)  # neither reads nor writes it

# 6. Clear the cache, e.g. after changing model files.
#    This removes every entry in the shared SQLite table, for all models.
cache = EmbeddingCache()
cache.reset()
cache.close()

shutdown_embed_pool()

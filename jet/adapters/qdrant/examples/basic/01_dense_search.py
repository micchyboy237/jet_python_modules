import uuid

from jet.adapters.llama_cpp.config import EMBED_DIMS
from jet.adapters.llama_cpp.embed_utils import embed
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

client = QdrantClient(url="http://localhost:6333")
COLLECTION_NAME = "dense_search"

# Create Collection
if not client.collection_exists(COLLECTION_NAME):
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBED_DIMS, distance=Distance.COSINE),
    )

# Indexing
docs = ["The giant panda is a bear.", "Python is a programming language."]
vectors = embed(docs, return_format="list")  # Uses your llama.cpp adapter

points = [
    PointStruct(id=str(uuid.uuid4()), vector=v, payload={"text": d})
    for d, v in zip(docs, vectors)
]
client.upsert(collection_name=COLLECTION_NAME, points=points)

# Searching
query_vec = embed("What is a panda?", return_format="list")
results = client.search(
    collection_name=COLLECTION_NAME, query_vector=query_vec, limit=5
)

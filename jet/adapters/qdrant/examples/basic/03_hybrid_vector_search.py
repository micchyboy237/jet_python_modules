from typing import List, Tuple

from jet.adapters.llama_cpp.config import EMBED_DIMS
from jet.adapters.llama_cpp.embed_utils import embed as jet_embed
from jet.db.qdrant.config import QDRANT_URL
from qdrant_client import QdrantClient, models

# Step 1: Initialize Client
client = QdrantClient(url=QDRANT_URL)

COLLECTION_NAME = "products"

# Step 2: Create Collection if it doesn't exist
if not client.collection_exists(COLLECTION_NAME):
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": models.VectorParams(
                size=EMBED_DIMS, distance=models.Distance.COSINE
            ),
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                modifier=models.Modifier.IDF,
            ),
        },
    )

    # Create Payload Indices for filtering
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="in_stock",
        field_schema=models.PayloadSchemaType.BOOL,
    )
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="sizes",
        field_schema=models.PayloadSchemaType.INTEGER,
    )
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="price",
        field_schema=models.PayloadSchemaType.FLOAT,
    )

# Step 3: Prepare Data
CATALOG: List[Tuple[int, str, float, bool, List[int]]] = [
    (1, "Nike Pegasus 40 running shoes", 139, True, [8, 9, 10, 11]),
    (2, "Nike Pegasus 41 running shoes", 145, True, [9, 10, 11]),
    (3, "Nike Pegasus Trail 4 trail running shoes", 149, True, [9, 10]),
    (4, "Nike Invincible 3 road running shoes", 179, True, [10, 11]),
    (5, "Adidas Ultraboost 22 running shoes", 189, False, [9, 10]),
    (6, "Brooks Ghost 15 neutral running shoes", 129, True, [10, 11]),
    (7, "Nike Air Zoom Structure 25 stability shoes", 129, True, [9, 10]),
    (8, "Nike Pegasus 40 womens running shoes", 139, False, [6, 7, 8]),
]

# Extract titles for batch embedding
titles = [item[1] for item in CATALOG]

# Step 4: Generate Dense Embeddings using jet adapters
print("Generating dense embeddings via llama.cpp...")
# jet_embed returns a list of lists if input is a list
dense_vectors = jet_embed(text=titles, return_format="list", show_progress=True)

# Step 5: Upsert Points
points = []
for i, (pid, title, price, stock, sizes) in enumerate(CATALOG):
    points.append(
        models.PointStruct(
            id=pid,
            vector={
                # Use pre-computed dense vector from jet
                "dense": dense_vectors[i],
                # Use models.Document to let Qdrant handle sparse/BM25 generation
                "sparse": models.Document(text=title, model="Qdrant/bm25"),
            },
            payload={"title": title, "price": price, "in_stock": stock, "sizes": sizes},
        )
    )

print(f"Upserting {len(points)} points...")
client.upsert(
    collection_name=COLLECTION_NAME,
    points=points,
)


# Step 6: Hybrid Search Function
def hybrid_search(query_text: str, limit: int = 4):
    print(f"Embedding query '{query_text}' via llama.cpp...")

    # 1. Embed query for dense search using jet
    query_dense_vector = jet_embed(text=query_text, return_format="list")

    # 2. Execute Hybrid Query
    return client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            # Dense Prefetch: Use pre-computed vector
            models.Prefetch(
                query=query_dense_vector,
                using="dense",
                limit=20,
            ),
            # Sparse Prefetch: Pass raw text, let Qdrant handle BM25
            models.Prefetch(
                query=models.Document(text=query_text, model="Qdrant/bm25"),
                using="sparse",
                limit=20,
            ),
        ],
        # Fusion: Reciprocal Rank Fusion
        query=models.RrfQuery(rrf=models.Rrf()),
        limit=limit,
    ).points


# Step 7: Run Search
print("\n--- Hybrid Search Results ---")
results = hybrid_search("Nike Pegasus 40")

for r in results:
    print(f"{r.score:.4f}  {r.payload['title']}")

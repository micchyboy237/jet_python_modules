"""
Qdrant Facets - Complete Working Examples
==========================================

This script demonstrates all facet capabilities and use cases in Qdrant:
- Group and Count by payload attributes
- Return Cardinality (exact and approximate)
- Unique Values Discovery
- Faceted Navigation (e-commerce sidebar)
- Dynamic Filtering with context
- Filter Options with contextual counts

Prerequisites:
    pip install qdrant-client numpy

Usage:
    python qdrant_facets_examples.py
"""

import os

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")


def setup_collection_with_facets():
    """
    Create a collection with proper payload indexes for faceting.
    Removes existing collection if it exists to ensure clean state.
    CRITICAL: You MUST create KEYWORD indexes on fields you want to facet on.
    """
    client = QdrantClient(url=QDRANT_URL)

    collection_name = "products"
    vector_size = 128

    # Remove existing collection if it exists
    try:
        client.delete_collection(collection_name=collection_name)
        print(f"✓ Deleted existing collection '{collection_name}'")
    except Exception:
        pass  # Collection doesn't exist, which is fine

    # Create fresh collection
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )
    print(f"✓ Created new collection '{collection_name}'")

    # Create payload indexes for faceting
    # These are REQUIRED before you can facet on these fields
    facet_fields = ["category", "brand", "color", "size"]

    for field in facet_fields:
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field,
            field_schema=PayloadSchemaType.KEYWORD,
        )
        print(f"✓ Created KEYWORD index for field: {field}")

    return client, collection_name


def insert_sample_products(client, collection_name):
    """Insert sample product data with various payload attributes"""

    products = [
        # Electronics category
        {
            "id": 1,
            "name": "Laptop Pro",
            "category": "electronics",
            "brand": "TechBrand",
            "color": "silver",
            "size": "15-inch",
            "price": 999,
        },
        {
            "id": 2,
            "name": "Wireless Mouse",
            "category": "electronics",
            "brand": "TechBrand",
            "color": "black",
            "size": "standard",
            "price": 29,
        },
        {
            "id": 3,
            "name": "USB-C Hub",
            "category": "electronics",
            "brand": "ConnectCo",
            "color": "gray",
            "size": "compact",
            "price": 49,
        },
        # Clothing category
        {
            "id": 4,
            "name": "Running Shoes",
            "category": "clothing",
            "brand": "SportMax",
            "color": "blue",
            "size": "10",
            "price": 89,
        },
        {
            "id": 5,
            "name": "Cotton T-Shirt",
            "category": "clothing",
            "brand": "ComfortWear",
            "color": "white",
            "size": "M",
            "price": 19,
        },
        {
            "id": 6,
            "name": "Winter Jacket",
            "category": "clothing",
            "brand": "WarmStyle",
            "color": "black",
            "size": "L",
            "price": 149,
        },
        {
            "id": 7,
            "name": "Yoga Pants",
            "category": "clothing",
            "brand": "SportMax",
            "color": "purple",
            "size": "S",
            "price": 45,
        },
        # Home & Kitchen
        {
            "id": 8,
            "name": "Coffee Maker",
            "category": "home",
            "brand": "BrewMaster",
            "color": "black",
            "size": "medium",
            "price": 79,
        },
        {
            "id": 9,
            "name": "Blender",
            "category": "home",
            "brand": "MixPro",
            "color": "red",
            "size": "large",
            "price": 59,
        },
        {
            "id": 10,
            "name": "Toaster",
            "category": "home",
            "brand": "BrewMaster",
            "color": "silver",
            "size": "small",
            "price": 39,
        },
    ]

    points = []
    for product in products:
        # Generate random vector (in real app, use actual embeddings)
        vector = np.random.random(128).tolist()

        point = PointStruct(
            id=product["id"],
            vector=vector,
            payload={
                "name": product["name"],
                "category": product["category"],
                "brand": product["brand"],
                "color": product["color"],
                "size": product["size"],
                "price": product["price"],
            },
        )
        points.append(point)

    client.upsert(collection_name=collection_name, points=points)
    print(f"✓ Inserted {len(points)} products\n")
    return len(points)


def group_and_count_by_category(client, collection_name):
    """
    EXAMPLE 3: Group and Count by Category

    Capability: Group and count vector records by specific payload attributes.
    This shows how many products exist in each category.
    Reference: https://medium.com/motivolog/how-facets-work-in-qdrant-an-under-the-hood-peek-0d1cf1244398
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 3: Group and Count by Category")
    print("=" * 60)

    # Basic facet request - returns top categories by count
    response = client.facet(
        collection_name=collection_name,
        key="category",
        limit=10,  # Return top 10 categories
    )

    print("\nProduct Distribution by Category:")
    print("-" * 40)
    for hit in response.hits:
        print(f"  {hit.value:15} → {hit.count} products")

    return response.hits


def get_exact_cardinality(client, collection_name):
    """
    EXAMPLE 4: Exact Cardinality Counts

    Capability: Return the count of points (cardinality) for values of a payload key.
    Uses exact=true for precise counts (slower but accurate).
    Reference: https://github.com/qdrant/qdrant/milestone/4?closed=1
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 4: Exact Cardinality Counts")
    print("=" * 60)

    # Get exact counts for brands
    response_exact = client.facet(
        collection_name=collection_name,
        key="brand",
        limit=10,
        exact=True,  # Ensures precise counting
    )

    print("\nExact Brand Distribution:")
    print("-" * 40)
    for hit in response_exact.hits:
        print(f"  {hit.value:15} → {hit.count} products (exact)")

    # Compare with approximate counts (faster)
    response_approx = client.facet(
        collection_name=collection_name,
        key="brand",
        limit=10,
        exact=False,  # Uses approximation (faster)
    )

    print("\nApproximate Brand Distribution:")
    print("-" * 40)
    for hit in response_approx.hits:
        print(f"  {hit.value:15} → {hit.count} products (approx)")

    return response_exact.hits


def discover_unique_values(client, collection_name):
    """
    EXAMPLE 5: Unique Values Discovery

    Capability: Discover which unique values exist for a payload key
    and know the number of points associated with each value.
    Reference: https://qdrant.tech/documentation/manage-data/payload/
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 5: Unique Values Discovery")
    print("=" * 60)

    # Discover all unique colors
    response = client.facet(
        collection_name=collection_name,
        key="color",
        limit=20,  # High limit to get all unique values
    )

    print("\nAll Available Colors:")
    print("-" * 40)
    unique_colors = []
    for hit in response.hits:
        unique_colors.append(hit.value)
        print(f"  • {hit.value:12} ({hit.count} items)")

    print(f"\nTotal unique colors found: {len(unique_colors)}")

    # Discover all sizes
    response_sizes = client.facet(collection_name=collection_name, key="size", limit=20)

    print("\nAll Available Sizes:")
    print("-" * 40)
    for hit in response_sizes.hits:
        print(f"  • {hit.value:12} ({hit.count} items)")

    return unique_colors


def build_faceted_navigation(client, collection_name):
    """
    EXAMPLE 6: Faceted Navigation Sidebar

    Use Case: Create sidebar filters that show users available filter options
    along with accurate counts.
    Reference: https://medium.com/@parichaydas/faceted-navigation-8941c3f87ec3
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 6: Faceted Navigation Sidebar")
    print("=" * 60)

    # Simulate building a sidebar with multiple facets
    facets = {}

    # Get category facets
    categories = client.facet(collection_name=collection_name, key="category", limit=10)
    facets["Category"] = [(hit.value, hit.count) for hit in categories.hits]

    # Get brand facets
    brands = client.facet(collection_name=collection_name, key="brand", limit=10)
    facets["Brand"] = [(hit.value, hit.count) for hit in brands.hits]

    # Get color facets
    colors = client.facet(collection_name=collection_name, key="color", limit=10)
    facets["Color"] = [(hit.value, hit.count) for hit in colors.hits]

    # Display sidebar
    print("\n🛍️  PRODUCT FILTERS SIDEBAR")
    print("=" * 40)

    for facet_name, values in facets.items():
        print(f"\n{facet_name}:")
        for value, count in sorted(values, key=lambda x: -x[1]):
            checkbox = "☐"
            print(f"  {checkbox} {value:15} ({count})")

    return facets


def dynamic_filtering_with_context(client, collection_name):
    """
    EXAMPLE 7: Dynamic Filtering with Context

    Use Case: Dynamically aggregate and count unique values in specific fields
    to help users understand data distribution within filtered subsets.
    Reference: https://qdrant.tech/blog/qdrant-1.12.x/
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 7: Dynamic Filtering with Context")
    print("=" * 60)

    # Scenario: User selects "electronics" category
    # Now show them what brands are available in electronics only

    print("\n📱 User selected: Category = 'electronics'")
    print("-" * 40)

    # Create filter for electronics category
    electronics_filter = Filter(
        must=[FieldCondition(key="category", match=MatchValue(value="electronics"))]
    )

    # Get brands available ONLY in electronics
    # NOTE: Using 'facet_filter' instead of 'filter' based on local client version
    response = client.facet(
        collection_name=collection_name,
        key="brand",
        limit=10,
        facet_filter=electronics_filter,  # Apply the filter
        exact=True,
    )

    print("\nAvailable Brands in Electronics:")
    for hit in response.hits:
        print(f"  • {hit.value:15} ({hit.count} products)")

    # Now get colors available in electronics
    response_colors = client.facet(
        collection_name=collection_name,
        key="color",
        limit=10,
        facet_filter=electronics_filter,
        exact=True,
    )

    print("\nAvailable Colors in Electronics:")
    for hit in response_colors.hits:
        print(f"  • {hit.value:15} ({hit.count} products)")

    # Multi-level filtering: electronics + specific brand
    print("\n\n🔍 User further filters: Brand = 'TechBrand'")
    print("-" * 40)

    techbrand_filter = Filter(
        must=[
            FieldCondition(key="category", match=MatchValue(value="electronics")),
            FieldCondition(key="brand", match=MatchValue(value="TechBrand")),
        ]
    )

    response_final = client.facet(
        collection_name=collection_name,
        key="color",
        limit=10,
        facet_filter=techbrand_filter,
        exact=True,
    )

    print("\nAvailable Colors for TechBrand Electronics:")
    for hit in response_final.hits:
        print(f"  • {hit.value:15} ({hit.count} products)")

    return response.hits


def filter_options_with_price_context(client, collection_name):
    """
    EXAMPLE 8: Filter Options with Price Context

    Use Case: A facet is a payload field shown to the user as a group of filter options,
    where facet count represents the number of points carrying each value.
    Reference: https://medium.com/@parichaydas/faceted-navigation-8941c3f87ec3
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 8: Filter Options with Price Context")
    print("=" * 60)

    # Scenario: User wants products under $100
    budget_filter = Filter(must=[FieldCondition(key="price", range={"lt": 100})])

    print("\n💰 Budget Filter: Products under $100")
    print("-" * 40)

    # What categories are available under $100?
    categories_under_100 = client.facet(
        collection_name=collection_name,
        key="category",
        limit=10,
        facet_filter=budget_filter,
        exact=True,
    )

    print("\nCategories with products under $100:")
    for hit in categories_under_100.hits:
        print(f"  ✓ {hit.value:15} ({hit.count} affordable options)")

    # What brands offer budget options?
    brands_under_100 = client.facet(
        collection_name=collection_name,
        key="brand",
        limit=10,
        facet_filter=budget_filter,
        exact=True,
    )

    print("\nBrands with products under $100:")
    for hit in brands_under_100.hits:
        print(f"  ✓ {hit.value:15} ({hit.count} budget items)")

    return categories_under_100.hits


def main():
    """Run all facet examples"""
    print("🚀 QDRANT FACETS - COMPLETE WORKING EXAMPLES")
    print("=" * 60)

    # Setup
    client, collection_name = setup_collection_with_facets()

    # Insert sample data
    num_products = insert_sample_products(client, collection_name)

    # Run all examples
    group_and_count_by_category(client, collection_name)
    get_exact_cardinality(client, collection_name)
    discover_unique_values(client, collection_name)
    build_faceted_navigation(client, collection_name)
    dynamic_filtering_with_context(client, collection_name)
    filter_options_with_price_context(client, collection_name)

    print("\n" + "=" * 60)
    print("✅ All examples completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()

"""
Qdrant Context Generator for RAG applications.

Generates a structured text representation of a Qdrant collection's schema,
configuration, and sample data to be used as context for LLMs.
"""

import json
from dataclasses import dataclass, field
from typing import List, Optional, Set

from qdrant_client import QdrantClient
from qdrant_client.http.models import Record


@dataclass
class QdrantContextSettings:
    """Settings for generating Qdrant context."""

    sample_rows: int = 3
    sample_chars: int = 100
    include_vector_stats: bool = True
    include_payload_schema: bool = True
    include_hnsw_config: bool = True
    include_optimizer_config: bool = True
    include_cluster_info: bool = False
    include_samples: bool = False  # New option
    diversity_payload_keys: Optional[List[str]] = None
    exclude_payload_keys: Set[str] = field(default_factory=set)

    def __post_init__(self):
        if self.diversity_payload_keys is None:
            self.diversity_payload_keys = ["code", "genres", "release_date"]


class QdrantContextGenerator:
    """Generates a text context describing a Qdrant collection."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        settings: Optional[QdrantContextSettings] = None,
    ):
        self.client = client
        self.collection_name = collection_name
        self.settings = settings or QdrantContextSettings()
        self.info = None
        self.cluster_info = None

    def connect(self):
        """Fetch collection info and cluster info."""
        self.info = self.client.get_collection(self.collection_name)
        try:
            self.cluster_info = self.client.collection_cluster_info(
                self.collection_name
            )
        except Exception:
            self.cluster_info = None

    def generate_context(self) -> str:
        """Generate the full context string."""
        if not self.info:
            self.connect()

        parts = []
        parts.append(f"# Collection Info: {self.collection_name}")

        # 1. General Status
        parts.append("\n## General Status")
        parts.append(f"- **Status**: `{self.info.status}`")
        parts.append(f"- **Total Points**: `{self.info.points_count}`")
        parts.append(
            f"- **Indexed Vectors Count**: `{self.info.indexed_vectors_count}`"
        )
        parts.append(f"- **Segments Count**: `{self.info.segments_count}`")

        # 2. Vector Config
        parts.append("\n## Vector Configuration")
        vectors_config = self.info.config.params.vectors
        if vectors_config:
            if isinstance(vectors_config, dict):
                for name, params in vectors_config.items():
                    parts.append(f"\n### Dense Vector '{name}'")
                    parts.append(f"- **Size**: `{params.size}`")
                    parts.append(f"- **Distance**: `{params.distance}`")
            else:
                parts.append("\n### Default Dense Vector")
                parts.append(f"- **Size**: `{vectors_config.size}`")
                parts.append(f"- **Distance**: `{vectors_config.distance}`")

        sparse_config = self.info.config.params.sparse_vectors
        if sparse_config:
            for name, params in sparse_config.items():
                parts.append(f"\n### Sparse Vector '{name}'")
                idf_status = "Yes" if str(params.modifier).lower() == "idf" else "No"
                parts.append(f"- **Uses IDF**: `{idf_status}`")

        # 3. Payload Schema
        if self.settings.include_payload_schema and self.info.payload_schema:
            parts.append("\n## Payload Indices")
            for field_name, index_info in self.info.payload_schema.items():
                parts.append(f"\n### Field: '{field_name}'")
                parts.append(f"- **Data Type**: `{index_info.data_type}`")
                parts.append(f"- **Indexed Points**: `{index_info.points}`")

        # 4. HNSW Config
        if self.settings.include_hnsw_config:
            parts.append("\n## HNSW Index Config")
            hnsw = self.info.config.hnsw_config
            parts.append(f"- **M**: `{hnsw.m}`")
            parts.append(f"- **Ef Construct**: `{hnsw.ef_construct}`")
            parts.append(f"- **Full Scan Threshold**: `{hnsw.full_scan_threshold}`")

        # 5. Sample Data (Conditional)
        if self.settings.include_samples:
            parts.append("\n## Sample Data")
            samples = self.get_sample_data()
            if samples:
                for i, point in enumerate(samples):
                    parts.append(f"\n### Sample {i + 1}")
                    parts.append(f"- **ID**: `{point.id}`")

                    # Format Payload
                    payload = point.payload or {}
                    filtered_payload = {
                        k: v
                        for k, v in payload.items()
                        if k not in self.settings.exclude_payload_keys
                    }

                    # Truncate long strings in payload
                    formatted_payload = {}
                    for k, v in filtered_payload.items():
                        if isinstance(v, str) and len(v) > self.settings.sample_chars:
                            formatted_payload[k] = (
                                v[: self.settings.sample_chars] + "..."
                            )
                        elif isinstance(v, list):
                            # Truncate list items if they are long strings
                            truncated_list = []
                            for item in v:
                                if (
                                    isinstance(item, str)
                                    and len(item) > self.settings.sample_chars
                                ):
                                    truncated_list.append(
                                        item[: self.settings.sample_chars] + "..."
                                    )
                                else:
                                    truncated_list.append(item)
                            formatted_payload[k] = truncated_list
                        else:
                            formatted_payload[k] = v

                    parts.append(
                        f"- **Payload**: ```json\n{json.dumps(formatted_payload, indent=2, default=str)}\n```"
                    )

                    # Note on vectors
                    if self.settings.include_vector_stats:
                        parts.append(f"- **Vectors**: Present (Hidden for brevity)")
            else:
                parts.append("\n*No sample data found.*")

        return "\n".join(parts)

    def get_sample_data(self) -> List[Record]:
        """Retrieve diverse sample points from the collection."""
        try:
            # Scroll to get random-ish points.
            # Note: Qdrant doesn't have a true random scroll without offset,
            # but starting from the beginning is standard for samples.
            records, _ = self.client.scroll(
                collection_name=self.collection_name,
                limit=self.settings.sample_rows,
                with_payload=True,
                with_vectors=False,
            )

            # If diversity keys are set, we might want to try to fetch more and pick diverse ones
            # For now, we return the first few found to keep it fast.
            return records
        except Exception as e:
            print(f"Warning: Could not fetch sample data: {e}")
            return []


def generate_qdrant_context(
    url: str,
    collection_name: str,
    api_key: Optional[str] = None,
    settings: Optional[QdrantContextSettings] = None,
) -> str:
    """Convenience function to generate context."""
    client = QdrantClient(url=url, api_key=api_key)
    generator = QdrantContextGenerator(client, collection_name, settings)
    try:
        return generator.generate_context()
    finally:
        client.close()

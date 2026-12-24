from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Literal, Union, overload

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = "jav_videos_v2"


@dataclass
class VideoRecord:
    """Represents a single JAV video record extracted from Qdrant."""

    id: str
    code: str
    episode: str
    video_id: str
    title: str
    url: str | None = None
    thumbnail: str | None = None
    preview: str | None = None
    details: str | None = None
    release_date: str | None = None
    genres: list[str] = field(default_factory=list)
    video_count: int = 0
    embedding: np.ndarray | None = field(default=None, repr=False)

    @classmethod
    def from_qdrant_payload(
        cls, payload: dict[str, Any], embedding: np.ndarray | None = None
    ) -> VideoRecord:
        """Create a VideoRecord from a Qdrant point payload.

        Priority for URL: url -> url_uncnsrd -> url_engsub
        """
        # Determine the best available URL
        url = payload.get("url")
        if not url:
            url = payload.get("url_uncnsrd")
        if not url:
            url = payload.get("url_engsub")

        return cls(
            id=payload.get("id", ""),
            code=payload.get("code", ""),
            episode=str(payload.get("episode", "")),
            video_id=payload.get("video_id", ""),
            title=payload.get("title", ""),
            url=url,
            thumbnail=payload.get("thumbnail"),
            preview=payload.get("preview"),
            details=payload.get("details"),
            release_date=payload.get("release_date"),
            genres=payload.get("genres") or [],
            video_count=payload.get("video_count", 0),
            embedding=embedding,
        )


def _get_qdrant_client() -> QdrantClient:
    """Initialize and return a Qdrant client."""
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


def _normalize_codes(code: str | list[str] | None) -> list[str] | None:
    """Normalize the code input to a list of strings.

    A single string is treated as a one-element list. None stays None.
    """
    if code is None:
        return None
    if isinstance(code, str):
        return [code]
    return code


def _load_rows(
    code: str | list[str] | None,
    limit: int | None,
    include_embeddings: bool,
) -> list[dict]:
    """Load raw rows from Qdrant jav_videos collection.

    Args:
        code: Optional video code or list of video codes to filter by.
        limit: Optional maximum number of records to return.
        include_embeddings: Whether to include vector embeddings in the result.

    Returns:
        List of dictionaries containing payload data and optionally embeddings.
    """
    client = _get_qdrant_client()

    codes = _normalize_codes(code)

    # Build filter if codes are provided
    scroll_filter = None
    if codes:
        scroll_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="code",
                    match=models.MatchAny(any=codes),
                )
            ]
        )

    all_points: list[models.Record] = []
    offset = None
    page_size = 100

    # Paginate through results using scroll
    while True:
        points, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=scroll_filter,
            limit=page_size,
            offset=offset,
            with_payload=True,
            with_vectors=include_embeddings,
        )
        all_points.extend(points)

        # Check if we've reached the limit
        if limit and len(all_points) >= limit:
            all_points = all_points[:limit]
            break

        # Check if there are more pages
        if next_offset is None:
            break

        offset = next_offset

    # Convert to list of dicts
    rows = []
    for point in all_points:
        row = {"payload": point.payload or {}}
        if include_embeddings and point.vector is not None:
            # Handle both single vector and named vectors
            if isinstance(point.vector, dict):
                # Use the 'semantic' dense vector if available
                vector_data = point.vector.get("semantic")
                if vector_data is not None:
                    row["vector"] = np.array(vector_data, dtype=np.float32)
            else:
                row["vector"] = np.array(point.vector, dtype=np.float32)
        rows.append(row)

    return rows


def get_missav_video_records_by_code(
    code: str | list[str] | None = None,
    limit: int | None = None,
) -> list[VideoRecord]:
    """Retrieve JAV video records from Qdrant by code(s).

    Args:
        code: Optional video code or list of video codes (e.g., 'hodv' or
              ['hodv', 'aldn']) to filter by. If None, returns all videos up
              to the limit.
        limit: Optional maximum number of records to return.

    Returns:
        List of VideoRecord objects.
    """
    rows = _load_rows(code=code, limit=limit, include_embeddings=False)
    return [VideoRecord.from_qdrant_payload(row["payload"]) for row in rows]


def get_missav_corpus_by_code(
    code: str | list[str] | None = None,
    limit: int | None = None,
):
    videos = get_missav_video_records_by_code(code, limit=limit)
    corpus = [f"{v.title}\n{v.details or ''}".strip() for v in videos]
    return corpus


@overload
def get_missav_videos_by_code(
    code: str | list[str] | None = None,
    limit: int | None = None,
    *,
    include_embeddings: Literal[False] = False,
) -> list[str]: ...


@overload
def get_missav_videos_by_code(
    code: str | list[str] | None = None,
    limit: int | None = None,
    *,
    include_embeddings: Literal[True],
) -> tuple[list[str], np.ndarray]: ...


def get_missav_videos_by_code(
    code: str | list[str] | None = None,
    limit: int | None = None,
    *,
    include_embeddings: bool = False,
) -> Union[list[str], tuple[list[str], np.ndarray]]:
    """Retrieve JAV video IDs and optionally their embeddings from Qdrant.

    Args:
        code: Optional video code or list of video codes to filter by.
        limit: Optional maximum number of records to return.
        include_embeddings: If True, also return embeddings as a numpy array.

    Returns:
        If include_embeddings is False: list of video_id strings.
        If include_embeddings is True: tuple of (list of video_id strings, numpy array of embeddings).
    """
    rows = _load_rows(code=code, limit=limit, include_embeddings=include_embeddings)

    video_ids = [row["payload"].get("video_id", "") for row in rows]

    if include_embeddings:
        embeddings = []
        for row in rows:
            if "vector" in row:
                embeddings.append(row["vector"])
            else:
                # Fallback: create zero vector if embedding not found
                embeddings.append(np.zeros(768, dtype=np.float32))

        if embeddings:
            return video_ids, np.stack(embeddings)
        else:
            return video_ids, np.empty((0, 768), dtype=np.float32)

    return video_ids


if __name__ == "__main__":
    from jet.adapters.turftopic.missav.main.main_services import main

    main()

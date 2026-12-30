"""
HTML Link Extraction Module

Provides utilities to extract hyperlinks along with their surrounding textual context
from HTML documents using the Unstructured library. Supports parsing from URLs, local files,
or raw HTML strings.
"""

import json
from typing import Optional
from urllib.parse import urljoin

from typing_extensions import TypedDict
from unstructured.partition.html import partition_html


class LinkExtractionResult(TypedDict, total=False):
    """
    Represents a single link extracted from an HTML element.

    Attributes:
        text: The full text content of the element containing the link.
        url: The fully resolved absolute URL of the link.
        original_url: The raw URL as found in the HTML (may be relative).
        element_type: The type of Unstructured element (e.g., 'ListItem', 'Text').
        link_text: The specific anchor text of the hyperlink, if available.
        parent_id: ID of the parent element in the document hierarchy.
        category_depth: Depth of the element relative to others of the same category.
        filename: Name of the source file, if applicable.
        last_modified: Last modified date of the source file.
        languages: Detected languages in the document or element.
        page_number: Page number if the source is a multi-page document.
    """

    text: str
    url: str
    original_url: str
    element_type: str
    link_text: Optional[str]
    parent_id: Optional[str]
    category_depth: Optional[int]
    filename: Optional[str]
    last_modified: Optional[str]
    languages: Optional[list[str]]
    page_number: Optional[int]


def extract_links_from_html(
    url: Optional[str] = None,
    filename: Optional[str] = None,
    text: Optional[str] = None,
    base_url: Optional[str] = None,
    include_metadata: bool = True,
    filter_by_element_type: Optional[list[str]] = None,
    min_text_length: int = 0,
) -> list[LinkExtractionResult]:
    """
    Extract hyperlinks with contextual text from HTML documents.

    Parses HTML content from a URL, local file, or raw string and extracts all hyperlinks.
    Each result includes the link URL, the surrounding text context, and optional metadata
    about the document structure.

    Args:
        url: A web URL to fetch and parse.
        filename: Path to a local HTML file to parse.
        text: Raw HTML string to parse.
        base_url: Base URL used to resolve relative links. Defaults to `url` if provided.
        include_metadata: If True, includes structural metadata (parent_id, depth, etc.).
        filter_by_element_type: List of element types to include (e.g., ['ListItem', 'Text']).
                                If None, all element types are included.
        min_text_length: Minimum character length of the element's text to be included.

    Returns:
        A list of LinkExtractionResult dictionaries.

    Raises:
        ValueError: If none or more than one of `url`, `filename`, or `text` is provided.
        Exception: If HTML parsing fails or the URL returns an error.

    Examples:
        >>> # Extract from a live URL
        >>> links = extract_links_from_html(url="https://example.com")

        >>> # Extract from a local file
        >>> links = extract_links_from_html(filename="index.html")

        >>> # Extract from raw HTML string
        >>> html = '<a href="/page">Click here</a>'
        >>> links = extract_links_from_html(text=html, base_url="https://example.com")
    """
    # Validate inputs: exactly one source must be provided
    sources_provided = sum([bool(url), bool(filename), bool(text)])
    if sources_provided != 1:
        raise ValueError("Exactly one of 'url', 'filename', or 'text' must be provided")

    if url and not base_url:
        base_url = url

    try:
        if url:
            elements = partition_html(url=url)
        elif filename:
            elements = partition_html(filename=filename)
        else:  # text is provided
            elements = partition_html(text=text)
    except Exception as e:
        raise Exception(f"Failed to parse HTML: {e}")

    extracted_links: list[LinkExtractionResult] = []

    for element in elements:
        # Filter by element type if specified
        if (
            filter_by_element_type
            and type(element).__name__ not in filter_by_element_type
        ):
            continue

        metadata_dict = element.metadata.to_dict()

        # Check for link-related metadata
        link_urls = metadata_dict.get("link_urls")
        if not link_urls:
            continue

        # Skip if text is too short
        if len(element.text.strip()) < min_text_length:
            continue

        link_texts = metadata_dict.get("link_texts", [])

        for idx, link_url in enumerate(link_urls):
            # Resolve relative URLs
            full_url = urljoin(base_url, link_url) if base_url else link_url

            # Safely get corresponding link text
            link_text = link_texts[idx] if idx < len(link_texts) else None

            # Build result dictionary
            link_data: LinkExtractionResult = {
                "text": element.text.strip(),
                "url": full_url,
                "original_url": link_url,
                "element_type": type(element).__name__,
                "link_text": link_text,
            }

            # Add optional metadata
            if include_metadata:
                link_data.update(
                    {
                        "parent_id": metadata_dict.get("parent_id"),
                        "category_depth": metadata_dict.get("category_depth"),
                        "filename": metadata_dict.get("filename"),
                        "last_modified": metadata_dict.get("last_modified"),
                        "languages": metadata_dict.get("languages"),
                        "page_number": metadata_dict.get("page_number"),
                    }
                )

            extracted_links.append(link_data)

    return extracted_links


if __name__ == "__main__":
    import shutil
    from pathlib import Path

    # --- Output Directory Configuration ---
    OUTPUT_DIR = Path(__file__).parent / "generated" / Path(__file__).stem
    shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Output directory initialized at: {OUTPUT_DIR}\n")

    # --- Example 1: Extract from Raw HTML String ---
    print("=" * 60)
    print("Example 1: Extract links from raw HTML text")
    print("=" * 60)

    sample_html = """
    <html>
    <body>
        <h1>Latest News</h1>
        <ul>
            <li><a href="/tech/ai-update">AI Breakthroughs in 2026</a></li>
            <li><a href="https://external.org/space">Mars Mission Update</a></li>
        </ul>
        <p>Footer <a href="/contact">Contact Us</a></p>
    </body>
    </html>
    """

    links_raw = extract_links_from_html(
        text=sample_html,
        base_url="https://news.example.com",
        include_metadata=True,
        filter_by_element_type=["ListItem", "Text"],
    )

    print(f"Found {len(links_raw)} links")

    # Save Example 1 output
    output_file_1 = OUTPUT_DIR / "raw_html_links.json"
    with open(output_file_1, "w", encoding="utf-8") as f:
        json.dump(links_raw, f, indent=2, ensure_ascii=False)
    print(f"Saved to: {output_file_1}\n")

    # --- Example 2: Extract from a Live URL ---
    print("=" * 60)
    print("Example 2: Extract links from CNN Lite")
    print("=" * 60)

    try:
        cnn_links = extract_links_from_html(
            url="https://lite.cnn.com/",
            include_metadata=False,
            min_text_length=15,
        )

        print(f"Found {len(cnn_links)} substantial links.")

        # Save Example 2 output
        output_file_2 = OUTPUT_DIR / "cnn_lite_links.json"
        with open(output_file_2, "w", encoding="utf-8") as f:
            json.dump(cnn_links, f, indent=2, ensure_ascii=False)
        print(f"Saved to: {output_file_2}\n")

    except Exception as e:
        print(f"Could not fetch URL: {e}")

    print(f"All outputs saved to: {OUTPUT_DIR}")

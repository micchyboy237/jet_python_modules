from typing import Optional
from urllib.parse import urljoin

from unstructured.partition.html import partition_html


def extract_links_from_html(
    url: Optional[str] = None,
    filename: Optional[str] = None,
    base_url: Optional[str] = None,
    include_metadata: bool = True,
    filter_by_element_type: Optional[list[str]] = None,
    min_text_length: int = 0,
) -> list[dict]:
    """
    Extract links with contextual text from HTML documents.

    Args:
        url: URL to fetch and parse HTML from
        filename: Local HTML file path to parse
        base_url: Base URL for resolving relative links (defaults to 'url' if provided)
        include_metadata: Whether to include additional metadata in results
        filter_by_element_type: List of element types to include (e.g., ['ListItem', 'Text'])
        min_text_length: Minimum length of text content to include

    Returns:
        List of dictionaries containing link information with context

    Raises:
        ValueError: If neither url nor filename is provided
        Exception: If HTML parsing fails
    """
    # Validate inputs
    if not url and not filename:
        raise ValueError("Either 'url' or 'filename' must be provided")

    if url and not base_url:
        base_url = url

    # Parse HTML
    try:
        if url:
            elements = partition_html(url=url)
        else:
            elements = partition_html(filename=filename)
    except Exception as e:
        raise Exception(f"Failed to parse HTML: {e}")

    # Extract links
    extracted_links = []

    for element in elements:
        # Filter by element type if specified
        if (
            filter_by_element_type
            and type(element).__name__ not in filter_by_element_type
        ):
            continue

        # Get metadata
        metadata_dict = element.metadata.to_dict()

        # Skip if no links
        if "link_urls" not in metadata_dict or not metadata_dict["link_urls"]:
            continue

        # Skip if text is too short
        if len(element.text.strip()) < min_text_length:
            continue

        # Process each link in the element
        for idx, link_url in enumerate(metadata_dict["link_urls"]):
            # Resolve relative URLs
            full_url = urljoin(base_url, link_url) if base_url else link_url

            # Build result dictionary
            link_data = {
                "text": element.text.strip(),
                "url": full_url,
                "original_url": link_url,
                "element_type": type(element).__name__,
            }

            # Add optional metadata
            if include_metadata:
                link_data.update(
                    {
                        "link_texts": metadata_dict.get("link_texts", [])[idx]
                        if idx < len(metadata_dict.get("link_texts", []))
                        else None,
                        "parent_id": metadata_dict.get("parent_id"),
                        "category_depth": metadata_dict.get("category_depth"),
                        "filename": metadata_dict.get("filename"),
                        "last_modified": metadata_dict.get("last_modified"),
                    }
                )

            extracted_links.append(link_data)

    return extracted_links


# Example usage
if __name__ == "__main__":
    # Example 1: Extract from URL
    print("=" * 60)
    print("Example 1: Extract links from CNN Lite")
    print("=" * 60)

    links = extract_links_from_html(
        url="https://lite.cnn.com/",
        include_metadata=True,
        min_text_length=10,
    )

    print(f"\nFound {len(links)} links\n")

    # Display first 5 links
    for i, link in enumerate(links[:5], 1):
        print(f"{i}. [{link['element_type']}]")
        print(f"   Text: {link['text']}")
        print(f"   URL: {link['url']}")
        if link.get("link_texts"):
            print(f"   Link Text: {link['link_texts']}")
        print()

    # Example 2: Extract from local file with filtering
    print("=" * 60)
    print("Example 2: Extract only ListItem elements from local file")
    print("=" * 60)

    # Uncomment to test with local file
    # links_filtered = extract_links_from_html(
    #     filename="page.html",
    #     filter_by_element_type=['ListItem'],
    #     include_metadata=False,
    # )
    # print(f"Found {len(links_filtered)} links in ListItems")

    # Example 3: Save to JSON
    import json

    print("=" * 60)
    print("Example 3: Save all links to JSON")
    print("=" * 60)

    output_file = "extracted_links.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(links, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(links)} links to {output_file}")

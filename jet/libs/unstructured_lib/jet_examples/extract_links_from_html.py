"""
HTML Link Extraction Module

Provides utilities to extract hyperlinks along with their surrounding textual context
from HTML documents using the Unstructured library.
"""

import json
import shutil
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin, urlparse

from typing_extensions import TypedDict
from unstructured.partition.html import partition_html


class LinkExtractionResult(TypedDict, total=False):
    """
    Represents a single link extracted from an HTML element.

    Attributes:
        text: The full text content of the element containing the link (Context).
        url: The fully resolved absolute URL of the link.
        original_url: The raw URL as found in the HTML.
        element_type: The type of Unstructured element (e.g., 'ListItem', 'Text').
        link_text: The specific anchor text of the hyperlink.
                   Only included if it provides unique information distinct from 'text'.
        is_internal: True if the link points to the same domain as the base_url.
        parent_id: ID of the parent element in the document hierarchy.
        category_depth: Depth of the element relative to others of the same category.
    """

    text: str
    url: str
    original_url: str
    element_type: str
    link_text: Optional[str]
    is_internal: bool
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
    """
    # Validate inputs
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
        else:
            elements = partition_html(text=text)
    except Exception as e:
        raise Exception(f"Failed to parse HTML: {e}")

    extracted_links: list[LinkExtractionResult] = []

    # Parse base domain for internal/external check
    base_domain = None
    if base_url:
        parsed_base = urlparse(base_url)
        base_domain = parsed_base.netloc

    for element in elements:
        if (
            filter_by_element_type
            and type(element).__name__ not in filter_by_element_type
        ):
            continue

        metadata_dict = element.metadata.to_dict()
        link_urls = metadata_dict.get("link_urls")

        if not link_urls:
            continue

        if len(element.text.strip()) < min_text_length:
            continue

        link_texts = metadata_dict.get("link_texts", [])
        element_text = element.text.strip()

        for idx, link_url in enumerate(link_urls):
            full_url = urljoin(base_url, link_url) if base_url else link_url
            raw_link_text = link_texts[idx] if idx < len(link_texts) else None

            # Determine if we need to store link_text separately
            final_link_text = None
            if raw_link_text and raw_link_text.strip() != element_text:
                final_link_text = raw_link_text.strip()

            # Determine if internal or external
            is_internal = False
            if base_domain:
                parsed_link = urlparse(full_url)
                # Consider it internal if the netloc matches or is empty (relative)
                is_internal = (
                    parsed_link.netloc == "" or parsed_link.netloc == base_domain
                )

            link_data: LinkExtractionResult = {
                "text": element_text,
                "url": full_url,
                "original_url": link_url,
                "element_type": type(element).__name__,
                "is_internal": is_internal,
            }

            if final_link_text:
                link_data["link_text"] = final_link_text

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
    # --- Output Directory Configuration ---
    OUTPUT_DIR = Path(__file__).parent / "generated" / Path(__file__).stem
    shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Output directory initialized at: {OUTPUT_DIR}\n")

    # --- Example 1: Complex Context ---
    print("=" * 60)
    print("Example 1: Demonstrating text vs link_text & Internal/External")
    print("=" * 60)

    sample_html = """
    <html>
    <body>
        <p>Please review the <a href="/docs/v2">Version 2 Documentation</a> before starting.</p>
        <h2><a href="/news">Latest Updates</a></h2>
        <p>Check out <a href="https://google.com">Google</a> for search.</p>
    </body>
    </html>
    """

    links = extract_links_from_html(
        text=sample_html,
        base_url="https://example.com",
        include_metadata=True,
    )

    for link in links:
        print(f"Element Type: {link['element_type']}")
        print(f"Full Context (text): '{link['text']}'")
        if link.get("link_text"):
            print(f"Anchor Text (link_text): '{link['link_text']}'")
        print(f"URL: {link['url']}")
        print(f"Is Internal: {link['is_internal']}\n")

    # Save Example 1
    with open(OUTPUT_DIR / "context_demo.json", "w") as f:
        json.dump(links, f, indent=2, ensure_ascii=False)

    # --- Example 2: CNN Lite ---
    print("=" * 60)
    print("Example 2: CNN Lite Extraction")
    print("=" * 60)

    try:
        cnn_links = extract_links_from_html(
            url="https://lite.cnn.com/",
            min_text_length=10,
        )
        print(f"Extracted {len(cnn_links)} links.")

        with open(OUTPUT_DIR / "cnn_lite.json", "w") as f:
            json.dump(
                cnn_links[:10], f, indent=2, ensure_ascii=False
            )  # Saving first 10 for brevity
        print(f"Saved sample to {OUTPUT_DIR / 'cnn_lite.json'}")

    except Exception as e:
        print(f"Error fetching CNN: {e}")

import requests
from typing import List, Dict

def web_search_tool(query: str, num_results: int = 5) -> List[Dict]:
    """
    Simulated web search tool.
    In production, replace with Tavily, Serper, or Google Custom Search API.
    """
    print(f"🔍 [Search Tool] Query: '{query}' | Limit: {num_results}")

    # Mock response for demonstration
    # Replace this block with actual API call:
    # response = requests.get("https://api.serper.dev/search", params={"q": query})
    # return response.json().get("organic", [])

    return [
        {
            "title": f"Result {i} for '{query}'",
            "url": f"https://example.com/source/{i}?q={query.replace(' ', '_')}",
            "snippet": f"Detailed information regarding {query}. This source provides credible data...",
            "domain": "example.com"
        }
        for i in range(1, num_results + 1)
    ]

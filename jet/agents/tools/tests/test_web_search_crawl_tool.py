import asyncio
import os
import sys

# Ensure the parent directory is in the path to import the correct module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jet.agents.tools.web_search_crawl_tool import Tools


async def test_with_real_services():
    """Test with your actual local services"""
    print("=" * 70)
    print("Testing Web Search & Crawl with Local Services")
    print("=" * 70)

    # Initialize tool
    tool = Tools()

    # Configure for YOUR setup
    tool.valves.CRAWL4AI_BASE_URL = "http://localhost:11235"
    tool.valves.SEARCH_WITH_SEARXNG = True
    tool.valves.SEARXNG_BASE_URL = "http://localhost:8888/search?format=json&q=<query>"

    # Configure for llama.cpp - IMPORTANT: Use openai/ prefix
    tool.valves.LLM_BASE_URL = "http://localhost:8080/v1"
    tool.valves.LLM_API_TOKEN = ""  # Empty if no auth
    tool.valves.LLM_PROVIDER = "openai/qwen3.5-uncensored:4b"  # Added openai/ prefix

    # Enable debugging
    tool.valves.DEBUG = True
    tool.valves.MORE_STATUS = True

    # Disable features you don't need for testing
    tool.valves.USE_PAGE_CACHE = False  # Skip cache for fresh tests
    tool.valves.PRELOAD_EMBEDDER = False  # Load on demand
    tool.valves.USE_SEMANTIC_FILTER = False  # Disable to speed up tests
    tool.valves.USE_LLM_URL_FILTER = False  # Disable to avoid LLM calls

    print("\n✓ Configuration:")
    print(f"  Crawl4AI: {tool.valves.CRAWL4AI_BASE_URL}")
    print(f"  SearXNG: {tool.valves.SEARCH_WITH_SEARXNG}")
    print(f"  LLM: {tool.valves.LLM_PROVIDER} @ {tool.valves.LLM_BASE_URL}")

    # Validate configuration
    tool._configure()

    return tool


async def test_llm_connection(tool):
    """Test if llama.cpp is responding"""
    print("\n" + "=" * 70)
    print("Test 1: LLM Connection (llama.cpp)")
    print("=" * 70)

    try:
        # Simple test call
        response = await tool._call_llm(
            prompt="Say 'Hello, this is a test'",
            system="You are a helpful assistant",
            provider=tool.valves.LLM_PROVIDER,
            temperature=0.1,
            max_tokens=20,
            timeout=10,
        )

        if response and response.strip():
            print(f"✓ LLM responded: {response[:100]}")
            return True
        else:
            print(f"✗ LLM returned empty response")
            print("  This might be a llama.cpp API format issue")
            return False
    except Exception as e:
        print(f"✗ LLM connection failed: {e}")
        import traceback

        traceback.print_exc()
        return False


async def test_searxng_connection(tool):
    """Test if SearXNG is responding"""
    print("\n" + "=" * 70)
    print("Test 2: SearXNG Connection")
    print("=" * 70)

    try:
        import aiohttp

        url = tool.valves.SEARXNG_BASE_URL.replace("<query>", "test")

        async with aiohttp.ClientSession() as session:
            async with session.get(url, timeout=10) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    results_count = len(data.get("results", []))
                    print(f"✓ SearXNG responded with {results_count} results")
                    return True
                else:
                    print(f"✗ SearXNG returned status {resp.status}")
                    return False
    except Exception as e:
        print(f"✗ SearXNG connection failed: {e}")
        return False


async def test_main_search_and_crawl(tool):
    """Test the main search_and_crawl function with direct URLs"""
    print("\n" + "=" * 70)
    print("Test 3: Main search_and_crawl Function (Direct URL)")
    print("=" * 70)

    try:

        async def mock_emitter(event):
            if event.get("type") == "status":
                print(f"  Status: {event['data']['description']}")
            elif event.get("type") == "citation":
                source = event["data"]["source"]["name"]
                print(f"  Citation: {source}")

        # Test with minimal settings - Direct URL crawl (no search)
        result = await tool.search_and_crawl(
            query="",  # Empty query = direct URL crawl only
            urls=["https://en.wikipedia.org/wiki/Python_(programming_language)"],
            max_results=1,  # Keep it small
            __event_emitter__=mock_emitter,
        )

        print(f"\n✓ search_and_crawl completed!")

        # Handle different return types (list or string)
        if isinstance(result, list):
            print(f"  Content items: {len(result)}")
            if result:
                print(f"\n  Sample content:")
                for i, item in enumerate(result[:1]):
                    print(f"    [{i + 1}] {item.get('topic', 'N/A')}")
                    summary = item.get("summary", "")
                    print(f"        {summary[:150]}...")
        elif isinstance(result, str):
            print(f"  Result: {result[:150]}...")

        return True

    except Exception as e:
        print(f"\n✗ search_and_crawl failed: {e}")
        import traceback

        traceback.print_exc()
        return False


async def test_search_and_crawl_with_query(tool):
    """Test search_and_crawl with a real query"""
    print("\n" + "=" * 70)
    print("Test 4: search_and_crawl with Query")
    print("=" * 70)

    try:

        async def mock_emitter(event):
            if event.get("type") == "status":
                print(f"  Status: {event['data']['description']}")

        # Test with a simple query
        result = await tool.search_and_crawl(
            query="What is Python programming?",
            max_results=2,  # Keep it small
            __event_emitter__=mock_emitter,
        )

        print(f"\n✓ Search query completed!")

        if isinstance(result, list):
            print(f"  Content items: {len(result)}")
        elif isinstance(result, str):
            print(f"  Result: {result[:150]}...")

        return True

    except Exception as e:
        print(f"\n✗ Search query failed: {e}")
        import traceback

        traceback.print_exc()
        return False


async def main():
    """Run all tests"""

    # Initialize and configure
    tool = await test_with_real_services()

    # Test individual services
    llm_ok = await test_llm_connection(tool)
    searxng_ok = await test_searxng_connection(tool)

    print("\n" + "=" * 70)
    print("Service Status Summary")
    print("=" * 70)
    print(f"  LLM (llama.cpp): {'✓ Working' if llm_ok else '✗ Failed'}")
    print(f"  SearXNG: {'✓ Working' if searxng_ok else '✗ Failed'}")

    # Run full workflow tests
    crawl_ok = await test_main_search_and_crawl(tool)

    if crawl_ok:
        await test_search_and_crawl_with_query(tool)

    print("\n" + "=" * 70)
    print("All tests completed!")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())

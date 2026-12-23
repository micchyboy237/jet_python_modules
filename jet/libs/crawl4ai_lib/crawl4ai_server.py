from typing import List, Optional

import uvicorn
from crawl4ai import (
    AsyncWebCrawler,
    BrowserConfig,
    CacheMode,
    CrawlerRunConfig,
    DefaultMarkdownGenerator,
    LLMConfig,
    LLMExtractionStrategy,
)
from crawl4ai.content_filter_strategy import PruningContentFilter
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Crawl4AI API Server", version="0.9.x")


class LLMConfigRequest(BaseModel):
    """Configuration for LLM-based extraction"""

    provider: str = Field(
        default="openai/qwen3.5-uncensored:4b",
        description="LLM provider and model (e.g., 'openai/model-name', 'ollama/llama3')",
    )
    base_url: str = Field(
        default="http://localhost:8080/v1", description="Base URL for LLM API endpoint"
    )
    api_token: Optional[str] = Field(
        default=None, description="API token (if required)"
    )
    temperature: float = Field(
        default=0.3, ge=0.0, le=2.0, description="LLM temperature"
    )
    max_tokens: Optional[int] = Field(
        default=2024, description="Max tokens for LLM response"
    )


class EmbeddingConfigRequest(BaseModel):
    """Configuration for embedding model"""

    provider: str = Field(
        default="openai/nomic-embed:1.5",
        description="Embedding model provider and name",
    )
    base_url: str = Field(
        default="http://192.168.68.150:8081/v1",
        description="Base URL for embedding API endpoint",
    )
    api_token: Optional[str] = Field(
        default=None, description="API token for embedding server"
    )


class ExtractionInstruction(BaseModel):
    """Instructions for LLM extraction"""

    instruction: str = Field(
        default="""Focus on extracting the core content. Summarize lengthy sections into concise points.
Include:
- Key concepts and explanations
- Important examples
- Critical details that enhance understanding
- Data from tables that support the main content
Exclude:
- Navigation elements
- Sidebars
- Footer content
- Marketing or promotional material
- Advertisements
- User comments
Format the output as clean markdown with proper code blocks and headers.""",
        description="Instruction for LLM extraction",
    )
    chunk_token_threshold: int = Field(
        default=4000, description="Max tokens per chunk for LLM processing"
    )
    apply_chunking: bool = Field(
        default=True, description="Whether to split content into chunks"
    )
    input_format: str = Field(
        default="fit_markdown",
        description="Input format for LLM: 'markdown', 'html', or 'fit_markdown'",
    )


class CrawlRequest(BaseModel):
    urls: List[str]

    # Browser configuration
    headless: bool = Field(default=True, description="Run browser in headless mode")
    light_mode: bool = Field(
        default=True, description="Enable light mode for faster crawling"
    )
    user_agent: Optional[str] = Field(
        default=None, description="Custom user agent string"
    )

    # Crawler configuration
    word_count_threshold: int = Field(
        default=50, description="Minimum word count for content"
    )
    only_text: bool = Field(default=True, description="Extract text only, no media")
    cache_mode: str = Field(
        default="bypass", description="Cache mode: 'enabled', 'disabled', or 'bypass'"
    )
    page_timeout: int = Field(default=60000, description="Page timeout in milliseconds")

    # LLM extraction (optional)
    enable_llm_extraction: bool = Field(
        default=False, description="Enable LLM-based content extraction"
    )
    llm_config: Optional[LLMConfigRequest] = None
    embedding_config: Optional[EmbeddingConfigRequest] = None
    extraction_instruction: Optional[ExtractionInstruction] = None

    # Content filtering
    enable_content_filter: bool = Field(
        default=True, description="Enable pruning content filter"
    )


@app.post("/crawl")
async def crawl(request: CrawlRequest):
    """
    Crawl URLs and extract content with optional LLM-based extraction.

    Supports:
    - Basic HTML-to-Markdown conversion
    - LLM-based structured extraction with custom models
    - Custom embedding models for semantic processing
    - Content filtering to remove noise
    """
    results = []

    # Build browser config
    browser_kwargs = {
        "headless": request.headless,
        "light_mode": request.light_mode,
    }
    if request.user_agent:
        browser_kwargs["user_agent"] = request.user_agent

    browser_config = BrowserConfig(**browser_kwargs)

    # Build crawler config
    crawler_kwargs = {
        "word_count_threshold": request.word_count_threshold,
        "only_text": request.only_text,
        "page_timeout": request.page_timeout,
    }

    # Set cache mode
    cache_mode_map = {
        "enabled": CacheMode.ENABLED,
        "disabled": CacheMode.DISABLED,
        "bypass": CacheMode.BYPASS,
    }
    crawler_kwargs["cache_mode"] = cache_mode_map.get(
        request.cache_mode, CacheMode.BYPASS
    )

    # Add content filter if enabled
    if request.enable_content_filter:
        md_generator = DefaultMarkdownGenerator(
            content_filter=PruningContentFilter(),
            options={"ignore_links": True, "escape_html": False},
        )
        crawler_kwargs["markdown_generator"] = md_generator

    # Add LLM extraction strategy if enabled
    if request.enable_llm_extraction and request.llm_config:
        # Create LLM config for extraction
        extraction_llm_config = LLMConfig(
            provider=request.llm_config.provider,
            base_url=request.llm_config.base_url.rstrip("/"),
            api_token=request.llm_config.api_token,
            temperature=request.llm_config.temperature,
            max_tokens=request.llm_config.max_tokens,
        )

        # Create embedding config if provided
        embedding_llm_config = None
        if request.embedding_config:
            embedding_llm_config = LLMConfig(
                provider=request.embedding_config.provider,
                base_url=request.embedding_config.base_url.rstrip("/"),
                api_token=request.embedding_config.api_token,
            )

        # Get extraction instruction
        instruction = ""
        chunk_threshold = 4000
        apply_chunking = True
        input_format = "fit_markdown"

        if request.extraction_instruction:
            instruction = request.extraction_instruction.instruction
            chunk_threshold = request.extraction_instruction.chunk_token_threshold
            apply_chunking = request.extraction_instruction.apply_chunking
            input_format = request.extraction_instruction.input_format

        # Create extraction strategy
        extraction_strategy = LLMExtractionStrategy(
            llm_config=extraction_llm_config,
            embedding_llm_config=embedding_llm_config,
            instruction=instruction,
            chunk_token_threshold=chunk_threshold,
            apply_chunking=apply_chunking,
            input_format=input_format,
            extra_args={
                "temperature": request.llm_config.temperature,
                "max_tokens": request.llm_config.max_tokens or 2024,
            },
            verbose=False,
        )

        crawler_kwargs["extraction_strategy"] = extraction_strategy

    crawler_config = CrawlerRunConfig(**crawler_kwargs)

    # Crawl each URL
    async with AsyncWebCrawler(config=browser_config) as crawler:
        for url in request.urls:
            try:
                result = await crawler.arun(url=url, config=crawler_config)

                result_dict = {
                    "url": url,
                    "success": result.success,
                    "markdown": result.markdown.raw_markdown
                    if hasattr(result.markdown, "raw_markdown")
                    else result.markdown,
                    "html": result.html,
                    "metadata": {
                        "title": result.metadata.get("title", "")
                        if result.metadata
                        else "",
                        "description": result.metadata.get("description", "")
                        if result.metadata
                        else "",
                    },
                    "media": {
                        "images": result.media.get("images", [])
                        if result.media
                        else [],
                        "videos": result.media.get("videos", [])
                        if result.media
                        else [],
                    },
                }

                # Add extracted content if LLM extraction was used
                if request.enable_llm_extraction and result.extracted_content:
                    result_dict["extracted_content"] = result.extracted_content

                # Add fit_markdown if available
                if hasattr(result.markdown, "fit_markdown"):
                    result_dict["fit_markdown"] = result.markdown.fit_markdown

                results.append(result_dict)

            except Exception as e:
                results.append(
                    {
                        "url": url,
                        "success": False,
                        "error": str(e),
                        "error_type": type(e).__name__,
                    }
                )

    return {"results": results}


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "Crawl4AI API Server"}


if __name__ == "__main__":
    print("=" * 70)
    print("Starting Crawl4AI API Server")
    print("=" * 70)
    print("Endpoints:")
    print("  POST /crawl     - Crawl URLs")
    print("  GET  /health    - Health check")
    print("=" * 70)

    uvicorn.run(app, host="0.0.0.0", port=11235)

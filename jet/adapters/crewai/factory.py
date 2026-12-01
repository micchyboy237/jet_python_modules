import sys
from pathlib import Path

crewai_paths = [
    "/Users/jethroestrada/Desktop/External_Projects/AI/agents/crewAI/lib/crewai/src",
    "/Users/jethroestrada/Desktop/External_Projects/AI/agents/crewAI/lib/crewai-core/src",
    "/Users/jethroestrada/Desktop/External_Projects/AI/agents/crewAI/lib/crewai-files/src",
    "/Users/jethroestrada/Desktop/External_Projects/AI/agents/crewAI/lib/crewai-tools/src",
]

for path in crewai_paths:
    if Path(path).exists():
        sys.path.insert(0, str(path))
    else:
        print(f"⚠️  Warning: Local CrewAI path not found: {path}")

from jet.adapters.crewai.llm import LLM
from jet.adapters.llama_cpp import config


def create_llm(
    model: str = config.LLM_MODEL,
    temperature: float = 0.3,
    max_tokens: int = 4096,
) -> LLM:
    """Create LLM instance pointing to local llama.cpp server"""
    llm_url = (
        config.LLM_BASE_URL or f"{config.LLM_BASE_HOST}/v1"
        if config.LLM_BASE_HOST
        else None
    )

    if not llm_url:
        raise ValueError(
            "LLM URL not configured. Set LLAMA_CPP_LLM_URL or LLAMA_CPP_LLM_HOST environment variable"
        )

    llm = LLM(
        model=model,
        base_url=llm_url,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    print(f"✓ LLM configured: {model} at {llm_url}")
    return llm

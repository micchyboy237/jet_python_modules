from deepagents import HarnessProfile, create_deep_agent, register_harness_profile
from langchain_openai import ChatOpenAI

# Register profile as before
LLM_MODEL_LG = "qwen3.5-uncensored:4b"
register_harness_profile(
    f"openai:{LLM_MODEL_LG}",
    HarnessProfile(
        system_prompt_suffix="You are a helpful coding assistant.",
        excluded_tools=frozenset({"execute"}),
        excluded_middleware={"SummarizationMiddleware"},
    ),
)

# Use standard ChatOpenAI now that the server template is fixed
model = ChatOpenAI(
    base_url="http://localhost:8080/v1",
    api_key="not-needed",
    model=LLM_MODEL_LG,
    temperature=0.2,
    max_tokens=4096,
    use_responses_api=False,
)

# Step 3: Create deep agent with tools
from langchain_community.tools import DuckDuckGoSearchRun

agent = create_deep_agent(
    model=model,
    tools=[DuckDuckGoSearchRun()],
    system_prompt="You are a research assistant. Use tools to find accurate information.",
)

# Step 4: Run the agent
result = agent.invoke(
    {"input": "What are the latest developments in quantum computing?"}
)
print(result)

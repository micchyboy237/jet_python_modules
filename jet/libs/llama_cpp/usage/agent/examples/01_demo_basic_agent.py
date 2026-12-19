"""
Demo 01: Basic Text Agent with Local Llama.cpp
Shows how to configure a custom client pointing to a local server
and run a simple conversational agent.
"""

from agents import Agent, Runner, set_default_openai_client, set_tracing_disabled
from jet.adapters.llama_cpp.config import LLM_BASE_URL, LLM_MODEL
from jet.adapters.llama_cpp.factory import get_async_llm_client

# 1. Configure Local Client
# Point to your llama.cpp server (default port 8080)
local_client = get_async_llm_client(LLM_BASE_URL)

# 2. Set Global Defaults
set_default_openai_client(local_client)
set_tracing_disabled(True)  # Disable tracing since we don't have an OpenAI key

# 3. Define Agent
agent = Agent(
    name="LocalHelper",
    instructions="You are a helpful assistant running locally on llama.cpp. Keep answers concise.",
    model=LLM_MODEL,
)

# 4. Run Agent
if __name__ == "__main__":
    print("Running basic agent...")
    result = Runner.run_sync(agent, "What is the capital of France?")
    print(f"Response: {result.final_output}")

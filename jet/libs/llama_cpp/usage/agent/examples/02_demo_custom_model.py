"""
Demo 02: Per-Agent Model Configuration
Shows how to specify different models for different agents
using OpenAIChatCompletionsModel.
"""

from agents import Agent, OpenAIChatCompletionsModel, Runner, set_tracing_disabled
from jet.adapters.llama_cpp.config import LLM_BASE_URL, LLM_MODEL, LLM_MODEL_LG
from jet.adapters.llama_cpp.factory import get_async_llm_client

# 1. Configure Client
client = get_async_llm_client(LLM_BASE_URL)

set_tracing_disabled(True)

# 2. Define Specific Models
# Replace these with the actual model names visible in your llama.cpp /v1/models endpoint
small_model = OpenAIChatCompletionsModel(model=LLM_MODEL, openai_client=client)

large_model = OpenAIChatCompletionsModel(model=LLM_MODEL_LG, openai_client=client)

# 3. Create Agents with Different Models
quick_agent = Agent(
    name="QuickResponder", instructions="Answer yes or no only.", model=small_model
)

detailed_agent = Agent(
    name="DetailedAnalyst",
    instructions="Provide a detailed explanation with examples.",
    model=large_model,
)

# 4. Run Agents
if __name__ == "__main__":
    print("--- Quick Agent ---")
    res1 = Runner.run_sync(quick_agent, "Is Python a good language for AI?")
    print(res1.final_output)

    print("\n--- Detailed Agent ---")
    res2 = Runner.run_sync(detailed_agent, "Is Python a good language for AI?")
    print(res2.final_output)

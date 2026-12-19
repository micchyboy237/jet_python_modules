"""
Demo 02: Per-Agent Model Configuration
Shows how to specify different models for different agents
using OpenAIChatCompletionsModel.
"""
from openai import AsyncOpenAI
from agents import Agent, Runner, OpenAIChatCompletionsModel, set_tracing_disabled

# 1. Configure Client
client = AsyncOpenAI(
    base_url="http://localhost:8080/v1",
    api_key="dummy"
)

set_tracing_disabled(True)

# 2. Define Specific Models
# Replace these with the actual model names visible in your llama.cpp /v1/models endpoint
small_model = OpenAIChatCompletionsModel(
    model="llama-3.2-1b-instruct", 
    openai_client=client
)

large_model = OpenAIChatCompletionsModel(
    model="llama-3.2-7b-instruct", 
    openai_client=client
)

# 3. Create Agents with Different Models
quick_agent = Agent(
    name="QuickResponder",
    instructions="Answer yes or no only.",
    model=small_model
)

detailed_agent = Agent(
    name="DetailedAnalyst",
    instructions="Provide a detailed explanation with examples.",
    model=large_model
)

# 4. Run Agents
if __name__ == "__main__":
    print("--- Quick Agent ---")
    res1 = Runner.run_sync(quick_agent, "Is Python a good language for AI?")
    print(res1.final_output)

    print("\n--- Detailed Agent ---")
    res2 = Runner.run_sync(detailed_agent, "Is Python a good language for AI?")
    print(res2.final_output)

"""
Demo 03: Function Tools
Shows how to expose Python functions as tools for the agent to use.
"""

from agents import Agent, Runner, function_tool, set_tracing_disabled
from jet.adapters.llama_cpp.config import LLM_BASE_URL, LLM_MODEL_LG
from jet.adapters.llama_cpp.factory import get_async_llm_client

# 1. Setup
client = get_async_llm_client(LLM_BASE_URL)
set_tracing_disabled(True)


# 2. Define Tools
@function_tool
def get_current_weather(city: str) -> str:
    """Get the current weather for a given city."""
    # In a real app, this would call a weather API
    return f"The weather in {city} is currently sunny and 72°F."


@function_tool
def calculate_bmi(weight_kg: float, height_m: float) -> float:
    """Calculate BMI given weight in kg and height in meters."""
    return round(weight_kg / (height_m**2), 2)


# 3. Create Agent with Tools
agent = Agent(
    name="ToolUser",
    instructions="You help users with weather and health calculations. Use tools when available.",
    tools=[get_current_weather, calculate_bmi],
    model=LLM_MODEL_LG,
)

# 4. Run Agent
if __name__ == "__main__":
    print("Testing tool usage...")

    # Test 1: Weather
    result1 = Runner.run_sync(agent, "What's the weather in Tokyo?")
    print(f"Weather Response: {result1.final_output}")

    # Test 2: BMI
    result2 = Runner.run_sync(
        agent, "My weight is 70kg and height is 1.75m. What is my BMI?"
    )
    print(f"BMI Response: {result2.final_output}")

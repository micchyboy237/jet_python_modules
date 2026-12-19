"""
Demo 04: Agent Handoffs
Shows how to create a triage agent that delegates to specialized agents.
"""
from openai import AsyncOpenAI
from agents import Agent, Runner, set_tracing_disabled

# 1. Setup
client = AsyncOpenAI(base_url="http://localhost:8080/v1", api_key="x")
set_tracing_disabled(True)

# 2. Define Specialized Agents
coding_agent = Agent(
    name="Coder",
    instructions="You are a Python expert. Write clean, efficient code.",
    model=None  # Uses default client/model
)

writing_agent = Agent(
    name="Writer",
    instructions="You are a creative writer. Use engaging language.",
    model=None
)

# 3. Define Triage Agent
triage_agent = Agent(
    name="Triage",
    instructions="""
    You are a router. 
    - If the user asks about code, programming, or debugging, hand off to 'Coder'.
    - If the user asks for stories, poems, or creative writing, hand off to 'Writer'.
    - Otherwise, answer yourself.
    """,
    handoffs=[coding_agent, writing_agent]
)

# 4. Run Workflow
if __name__ == "__main__":
    print("--- Routing to Coder ---")
    res1 = Runner.run_sync(triage_agent, "Write a Python function to reverse a string.")
    print(res1.final_output)

    print("\n--- Routing to Writer ---")
    res2 = Runner.run_sync(triage_agent, "Write a short haiku about rain.")
    print(res2.final_output)

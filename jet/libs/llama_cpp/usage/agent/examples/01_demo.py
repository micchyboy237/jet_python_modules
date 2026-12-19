from agents import Agent, Runner, set_default_openai_client, set_tracing_disabled
from jet.adapters.llama_cpp.config import LLM_BASE_URL, LLM_MODEL
from openai import AsyncOpenAI

# Disable tracing if you don't have an OpenAI API key for it
set_tracing_disabled(True)

# Create custom client pointing to your llama.cpp server
custom_client = AsyncOpenAI(
    base_url=LLM_BASE_URL,  # Your llama.cpp server URL
    api_key="not-needed",  # llama.cpp typically doesn't require authentication
)

# Set as default for all agents
set_default_openai_client(custom_client)

# Switch to Chat Completions API (llama.cpp may not support Responses API)
from agents import set_default_openai_api

set_default_openai_api("chat_completions")

# Now create and run agents normally
agent = Agent(
    name="LocalAssistant",
    instructions="You are a helpful assistant running locally",
    model=LLM_MODEL,
)

result = Runner.run_sync(agent, "Hello from llama.cpp!")
print(result.final_output)

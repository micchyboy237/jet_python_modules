from agents import Agent, OpenAIChatCompletionsModel, Runner, set_tracing_disabled
from jet.adapters.llama_cpp.config import LLM_BASE_URL, LLM_MODEL_LG
from openai import AsyncOpenAI

set_tracing_disabled(True)

# Create client for llama.cpp LLM
llm_client = AsyncOpenAI(base_url=LLM_BASE_URL, api_key="dummy-key")

# Create explicit model instance
local_model = OpenAIChatCompletionsModel(
    model=LLM_MODEL_LG,  # Your llama.cpp model name
    openai_client=llm_client,
)

# Assign to specific agent
agent = Agent(name="LocalAgent", instructions="You run on llama.cpp", model=local_model)

result = Runner.run_sync(agent, "Explain quantum computing")
print(result.final_output)

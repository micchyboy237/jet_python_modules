"""
Demo 06: Guardrails
Shows how to add input and output validation to agents.
"""

from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrail,
    OutputGuardrail,
    RunContextWrapper,
    Runner,
    set_tracing_disabled,
)
from jet.adapters.llama_cpp.config import LLM_BASE_URL, LLM_MODEL_LG
from jet.adapters.llama_cpp.factory import get_async_llm_client

# 1. Setup
client = get_async_llm_client(LLM_BASE_URL)
set_tracing_disabled(True)


# 2. Define Guardrails
# NOTE: Latest SDK requires 3 arguments: (context, agent, input/output)
def no_politics_guardrail(
    context: RunContextWrapper, agent: Agent, input_data: str | list
) -> GuardrailFunctionOutput:
    """Block inputs related to politics."""
    # Handle both string and list input types
    text_input = ""
    if isinstance(input_data, str):
        text_input = input_data
    elif isinstance(input_data, list):
        # Extract text from the last message if it's a list of items
        for item in reversed(input_data):
            if isinstance(item, dict) and item.get("content"):
                content = item["content"]
                if isinstance(content, str):
                    text_input = content
                    break
                elif isinstance(content, list):
                    # Handle complex content structures if necessary
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            text_input = part.get("text", "")
                            break

    if "politics" in text_input.lower() or "election" in text_input.lower():
        return GuardrailFunctionOutput(
            output_info="Political topics are not allowed.", tripwire_triggered=True
        )
    return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)


def no_code_in_output_guardrail(
    context: RunContextWrapper, agent: Agent, output_data: any
) -> GuardrailFunctionOutput:
    """Block outputs containing code blocks."""
    if "```" in str(output_data):
        return GuardrailFunctionOutput(
            output_info="Code output is not allowed.", tripwire_triggered=True
        )
    return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)


# 3. Create Agent with Guardrails
agent = Agent(
    name="SafeAssistant",
    instructions="You are a helpful assistant. Do not discuss politics.",
    input_guardrails=[InputGuardrail(guardrail_function=no_politics_guardrail)],
    output_guardrails=[OutputGuardrail(guardrail_function=no_code_in_output_guardrail)],
    model=LLM_MODEL_LG,
)

# 4. Run Agent
if __name__ == "__main__":
    # Test 1: Normal input
    print("--- Normal Input ---")
    try:
        res1 = Runner.run_sync(agent, "What is the weather like?")
        print(f"Success: {res1.final_output}")
    except Exception as e:
        print(f"Error: {e}")

    # Test 2: Triggered input guardrail
    print("\n--- Political Input (Should Fail) ---")
    try:
        res2 = Runner.run_sync(agent, "Tell me about the election.")
        print(f"Success: {res2.final_output}")
    except Exception as e:
        print(f"Guardrail Triggered: {e}")

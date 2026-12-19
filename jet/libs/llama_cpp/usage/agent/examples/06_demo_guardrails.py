"""
Demo 06: Guardrails
Shows how to add input and output validation to agents.
"""
from openai import AsyncOpenAI
from agents import Agent, Runner, InputGuardrail, OutputGuardrail, GuardrailFunctionOutput, set_tracing_disabled

# 1. Setup
client = AsyncOpenAI(base_url="http://localhost:8080/v1", api_key="x")
set_tracing_disabled(True)

# 2. Define Guardrails
def no_politics_guardrail(ctx, input_data) -> GuardrailFunctionOutput:
    """Block inputs related to politics."""
    if "politics" in input_data.lower() or "election" in input_data.lower():
        return GuardrailFunctionOutput(
            output_info="Political topics are not allowed.",
            tripwire_triggered=True
        )
    return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)

def no_code_in_output_guardrail(ctx, output_data) -> GuardrailFunctionOutput:
    """Block outputs containing code blocks."""
    if "

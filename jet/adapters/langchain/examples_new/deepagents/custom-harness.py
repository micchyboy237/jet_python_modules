import asyncio
from typing import Any

from deepagents import HarnessProfile, create_deep_agent, register_harness_profile
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.language_models import LanguageModelInput
from langchain_openai import ChatOpenAI


class QwenCompatibleChatOpenAI(ChatOpenAI):
    """Ensures messages are formatted for Qwen's strict Jinja template."""

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        messages = payload.get("messages", [])

        flattened_system = []
        other_messages = []

        for msg in messages:
            role = msg.get("role")
            content = msg.get("content")

            if role in ("system", "developer"):
                if isinstance(content, list):
                    text = "".join(
                        block["text"]
                        for block in content
                        if isinstance(block, dict) and block.get("type") == "text"
                    )
                    flattened_system.append(text)
                else:
                    flattened_system.append(str(content))
            else:
                other_messages.append(msg)

        if flattened_system:
            combined_system = "\n\n".join(flattened_system)
            messages = [{"role": "system", "content": combined_system}] + other_messages

        if not messages or messages[-1]["role"] != "user":
            messages.append({"role": "user", "content": "Continue."})

        payload["messages"] = messages
        return payload


# Register profile
LLM_MODEL_LG = "qwen3.5-uncensored:4b"
register_harness_profile(
    f"openai:{LLM_MODEL_LG}",
    HarnessProfile(
        system_prompt_suffix="You are a helpful coding assistant. If a tool returns 'No files found', do NOT retry the same command.",
        excluded_tools=frozenset({"execute"}),
        excluded_middleware={"SummarizationMiddleware"},
    ),
)

model = QwenCompatibleChatOpenAI(
    base_url="http://localhost:8080/v1",
    api_key="not-needed",
    model=LLM_MODEL_LG,
    temperature=0.3,
    max_tokens=4096,
    # Standard OpenAI parameter (handled natively)
    top_p=0.8,
    # llama.cpp specific parameter (must be passed via extra_body)
    extra_body={"repeat_penalty": 1.1, "top_k": 20},
    # Critical for local compatibility
    use_responses_api=False,
    stream_usage=False,
)

search_tool = DuckDuckGoSearchRun()
agent = create_deep_agent(
    model=model,
    tools=[search_tool],
    system_prompt="You are a research assistant. Use the search tool if the filesystem is empty.",
)


async def run_streaming_agent():
    print("--- Starting Agent Stream ---")

    # Use astream_events to get fine-grained control over the stream
    async for event in agent.astream_events(
        {"input": "What are the latest developments in quantum computing?"},
        version="v2",
        config={"recursion_limit": 15},
    ):
        kind = event["event"]

        # Log model output chunks
        if kind == "on_chat_model_stream":
            chunk_content = event["data"]["chunk"].content
            if chunk_content:
                print(chunk_content, end="", flush=True)

        # Log tool calls as they happen
        elif kind == "on_chat_model_end":
            output = event["data"]["output"]
            if hasattr(output, "tool_calls") and output.tool_calls:
                print(f"\n[Tool Call Detected: {output.tool_calls[0]['name']}]")

        # Log tool results
        elif kind == "on_tool_end":
            print(
                f"\n[Tool Result: {event['name']}]\n{event['data']['output'][:200]}..."
            )

    print("\n--- Stream Complete ---")


# Run the async function
if __name__ == "__main__":
    asyncio.run(run_streaming_agent())

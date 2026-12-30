# /Users/jethroestrada/Desktop/External_Projects/AI/examples/langchain-docs/src/code-samples/langchain/agents-streaming-progress.py

# Import your custom wrapper
from jet.adapters.langchain.chat_llama_cpp import LlamaCppChatModel
from langchain.agents import create_agent
from langchain.messages import AIMessage, HumanMessage
from langchain.tools import tool


@tool
def search(query: str) -> str:
    """Search for information."""
    return f"Results for: {query}"


# Initialize your custom local model
# This uses the defaults from jet.adapters.llama_cpp.config (LLM_BASE_URL, LLM_MODEL_LG)
local_model = LlamaCppChatModel(temperature=0.7)

agent = create_agent(
    model=local_model,  # Pass the custom model instance instead of a string
    tools=[search],
)

for chunk in agent.stream(
    {
        "messages": [
            {"role": "user", "content": "Search for AI news and summarize the findings"}
        ]
    },
    stream_mode="values",
    version="v2",
):
    # Each chunk contains the full state at that point
    latest_message = chunk["data"]["messages"][-1]
    if latest_message.content:
        if isinstance(latest_message, HumanMessage):
            print(f"User: {latest_message.content}")
        elif isinstance(latest_message, AIMessage):
            print(f"Agent: {latest_message.content}")
    elif latest_message.tool_calls:
        print(f"Calling tools: {[tc['name'] for tc in latest_message.tool_calls]}")

if __name__ == "__main__":
    chunks = list(
        agent.stream(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Search for AI news and summarize the findings",
                    }
                ]
            },
            stream_mode="values",
            version="v2",
        )
    )
    assert chunks and all(chunk["type"] == "values" for chunk in chunks), chunks
    assert isinstance(chunks[-1]["data"]["messages"][-1], AIMessage), chunks[-1]
    print("✓ agents streaming progress emits a state snapshot per step")

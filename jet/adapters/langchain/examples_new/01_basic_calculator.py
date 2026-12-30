from jet.adapters.langchain.chat_llama_cpp import LlamaCppChatModel
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

# 1. Initialize the Local Model
# Ensure your llama.cpp server is running at the URL specified in your env vars or config
model = LlamaCppChatModel(temperature=0)


# 2. Define Tools
@tool
def multiply(a: int, b: int) -> int:
    """Multiply `a` and `b`."""
    return a * b


@tool
def add(a: int, b: int) -> int:
    """Adds `a` and `b`."""
    return a + b


@tool
def divide(a: int, b: int) -> float:
    """Divide `a` and `b`."""
    if b == 0:
        raise ValueError("Cannot divide by zero")
    return a / b


# 3. Augment the LLM with tools and FORCE usage
tools = [add, multiply, divide]
tools_by_name = {tool.name: tool for tool in tools}
model_with_tools = model.bind_tools(
    tools, tool_choice="any"
)  # Forces the model to pick a tool


# 4. Execute the Calculator Logic
def run_calculator(query: str):
    print(f"🤖 User: {query}")

    # Initial invocation
    messages = [HumanMessage(content=query)]
    response = model_with_tools.invoke(messages)

    # Check if the model wants to use a tool
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            print(f"🛠️  Calling tool: {tool_name} with args {tool_args}")

            # Execute the tool
            selected_tool = tools_by_name[tool_name]
            try:
                observation = selected_tool.invoke(tool_args)
            except Exception as e:
                observation = f"Error: {str(e)}"

            print(f"📝 Observation: {observation}")

            # Append the AI's request and the tool's result to the history
            messages.append(response)
            messages.append(
                ToolMessage(content=str(observation), tool_call_id=tool_call["id"])
            )

        # Invoke the model again with the tool results
        print("🔄 Getting final answer...")
        final_response = model_with_tools.invoke(messages)
        print(f"✅ Final Answer: {final_response.content}")
    else:
        # If no tool was called, just print the direct response
        print(f"✅ Answer: {response.content}")


# 5. Test Cases
if __name__ == "__main__":
    # Test 1: Simple Addition
    run_calculator("What is 25 plus 17?")

    print("\n" + "=" * 40 + "\n")

    # Test 2: Multiplication and Division
    run_calculator(
        "If I have 12 boxes with 8 items each, and I share them equally among 4 people, how many does each person get?"
    )

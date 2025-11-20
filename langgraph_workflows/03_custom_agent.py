from typing import TypedDict, Annotated, Sequence
import operator
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from dotenv import load_dotenv

load_dotenv()

@tool
def search(query: str):
    """Searches the web (mock)."""
    return f"Mock search results for: {query}"

# Define state
# We use 'Annotated' with 'operator.add' to define that messages should be appended
# rather than overwritten when the state is updated.
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]

def main():
    tools = [search]
    # We bind tools to the LLM so it knows it can call them
    llm = ChatOpenAI(model="gpt-3.5-turbo").bind_tools(tools)

    # Node: Call Model
    def call_model(state):
        messages = state['messages']
        response = llm.invoke(messages)
        return {"messages": [response]}

    # Conditional Edge Logic
    def should_continue(state):
        messages = state['messages']
        last_message = messages[-1]
        # If the LLM decided to call a tool, we route to the 'tools' node
        if last_message.tool_calls:
            return "tools"
        # Otherwise we end
        return "end"

    # Build Graph
    workflow = StateGraph(AgentState)

    workflow.add_node("agent", call_model)
    workflow.add_node("tools", ToolNode(tools))

    workflow.set_entry_point("agent")

    # Conditional edge from agent
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "end": END,
        },
    )

    # From tools, we always go back to the agent
    workflow.add_edge("tools", "agent")

    app = workflow.compile()

    print("--- Agent Loop ---")
    inputs = {"messages": [HumanMessage(content="Search for LangGraph tutorials")]}

    try:
        # app.stream yields the state update at each step
        for output in app.stream(inputs):
            for key, value in output.items():
                print(f"Node '{key}' output:")
                # print(value) # verbose
                print("State updated.")
                print("----")
    except Exception as e:
        print(f"Error running agent: {e}")

if __name__ == "__main__":
    main()

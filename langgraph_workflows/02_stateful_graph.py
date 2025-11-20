from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

load_dotenv()

# Define state
class State(TypedDict):
    question: str
    answer: str

# Define the router function (conditional edge logic)
def router(state: State) -> Literal["weather", "general"]:
    if "weather" in state["question"].lower():
        return "weather"
    return "general"

# Define nodes
def weather_node(state: State):
    print("--- Routing to Weather Node ---")
    return {"answer": "I can't check the real weather, but it's always sunny in Python land!"}

def general_node(state: State):
    print("--- Routing to General Node ---")
    llm = ChatOpenAI(model="gpt-3.5-turbo")
    try:
        response = llm.invoke(state["question"])
        return {"answer": response.content}
    except Exception as e:
        return {"answer": f"Error calling LLM: {e}"}

def main():
    builder = StateGraph(State)

    builder.add_node("weather_node", weather_node)
    builder.add_node("general_node", general_node)

    # Set a conditional entry point
    # Based on the output of 'router', we go to either 'weather_node' or 'general_node'
    builder.set_conditional_entry_point(
        router,
        {
            "weather": "weather_node",
            "general": "general_node"
        }
    )

    # Both nodes go to END
    builder.add_edge("weather_node", END)
    builder.add_edge("general_node", END)

    graph = builder.compile()

    # Test Weather Path
    print("\n--- Test 1: Weather Query ---")
    result = graph.invoke({"question": "What is the weather today?"})
    print(f"Result: {result['answer']}")

    # Test General Path
    print("\n--- Test 2: General Query ---")
    result = graph.invoke({"question": "What is 2 + 2?"})
    print(f"Result: {result['answer']}")

if __name__ == "__main__":
    main()

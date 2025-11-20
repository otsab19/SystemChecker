from typing import TypedDict
from langgraph.graph import StateGraph, END

# Define the state structure
# The state is passed between nodes in the graph
class State(TypedDict):
    input: str
    output: str

# Define nodes
# Nodes are functions that modify the state
def step_one(state: State):
    print("--- Step One Executing ---")
    # We update the 'output' key in the state
    return {"output": state["input"] + " -> Step 1"}

def step_two(state: State):
    print("--- Step Two Executing ---")
    # We take the previous output and append to it
    return {"output": state["output"] + " -> Step 2"}

def main():
    # 1. Build the graph
    builder = StateGraph(State)

    # 2. Add nodes
    builder.add_node("step_one", step_one)
    builder.add_node("step_two", step_two)

    # 3. Define edges
    # Set the starting node
    builder.set_entry_point("step_one")

    # Define flow: step_one -> step_two -> END
    builder.add_edge("step_one", "step_two")
    builder.add_edge("step_two", END)

    # 4. Compile the graph
    graph = builder.compile()

    # 5. Invoke the graph
    print("Starting Graph...")
    result = graph.invoke({"input": "Start"})
    print(f"Final Result: {result}")

if __name__ == "__main__":
    main()

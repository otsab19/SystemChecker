import os
import sys

# Ensure python path includes the repo root so that `system_analyst` package can be imported
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

import asyncio
from typing import TypedDict, Annotated, Sequence
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.tools import tool
from system_analyst.knowledge_base import search_knowledge_base

# Define the state
class AgentState(TypedDict):
    messages: Sequence[BaseMessage]

async def main():
    print("Starting agent script...")
    # Check API Key
    if "GOOGLE_API_KEY" not in os.environ:
        print("Error: GOOGLE_API_KEY environment variable not set.")
        print("Please set it in your .env file or environment.")
        return

    # Initialize MCP Client to connect to our local server
    # We run the server as a subprocess
    server_script = os.path.abspath(os.path.join(os.path.dirname(__file__), "server.py"))

    # Ensure python path for the subprocess includes the repo root
    env = os.environ.copy()
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if "PYTHONPATH" in env:
        env["PYTHONPATH"] += os.pathsep + repo_root
    else:
        env["PYTHONPATH"] = repo_root

    mcp_client = MultiServerMCPClient(
        {
            "system": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [server_script],
                "env": env
            }
        }
    )

    print("Connecting to System MCP Server...")
    try:
        # Get tools from MCP server
        mcp_tools = await mcp_client.get_tools()
    except Exception as e:
        print(f"Failed to connect to MCP server: {e}")
        return

    # Define local tools
    @tool
    def search_kb(query: str) -> str:
        """Searches the knowledge base for troubleshooting info."""
        return search_knowledge_base(query)

    all_tools = mcp_tools + [search_kb]

    # Initialize LLM
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)

    # Bind tools to LLM
    llm_with_tools = llm.bind_tools(all_tools)

    # Define nodes
    def agent_node(state: AgentState):
        messages = state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    tool_node = ToolNode(all_tools)

    # Define Graph
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_node)

    workflow.set_entry_point("agent")

    def should_continue(state: AgentState):
        last_message = state["messages"][-1]
        if last_message.tool_calls:
            return "tools"
        return END

    workflow.add_conditional_edges("agent", should_continue)
    workflow.add_edge("tools", "agent")

    app = workflow.compile()

    # Interactive loop
    print("\nSystem Analyst Agent Ready (using Gemini & MCP)")
    print("Type 'quit' to exit.")

    while True:
        try:
            user_input = input("\nUser: ")
            if user_input.lower() in ["quit", "exit"]:
                break

            initial_state = {"messages": [HumanMessage(content=user_input)]}

            print("Analyst is thinking...", end="", flush=True)

            final_message = None
            async for event in app.astream(initial_state):
                for node, state_update in event.items():
                    if node == "agent":
                        # Capture the latest message from the agent
                        final_message = state_update['messages'][-1]
                    elif node == "tools":
                        print(".", end="", flush=True)

            if final_message:
                print(f"\n\nAnalyst: {final_message.content}")
            else:
                print("\n\nAnalyst: (No response)")

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"\nError: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main())

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

# Define a custom tool
@tool
def add(a: int, b: int) -> int:
    """Adds two numbers together."""
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    """Multiplies two numbers."""
    return a * b

def main():
    tools = [add, multiply]
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

    # Define the prompt for the agent
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Use the tools provided to perform calculations."),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])

    # Create the agent
    agent = create_tool_calling_agent(llm, tools, prompt)

    # Create the executor
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

    print("--- Agent Execution ---")
    try:
        response = agent_executor.invoke({"input": "What is 3 plus 5 multiplied by 2?"})
        print(f"Final Answer: {response['output']}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()

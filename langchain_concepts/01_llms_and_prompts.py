from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Ensure OPENAI_API_KEY is set
if not os.getenv("OPENAI_API_KEY"):
    print("WARNING: OPENAI_API_KEY is not set in the environment. This script may fail.")

def main():
    # 1. Initialize the LLM
    # We use ChatOpenAI which interfaces with OpenAI's chat models
    print("Initializing LLM...")
    try:
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
    except Exception as e:
        print(f"Error initializing LLM: {e}")
        return

    # 2. Basic invocation
    print("\n--- Basic LLM Invocation ---")
    try:
        response = llm.invoke("What is LangChain?")
        print(f"Response: {response.content}")
    except Exception as e:
        print(f"Error during invocation: {e}")

    # 3. Using Prompt Templates
    print("\n--- Using Prompt Templates ---")
    # Prompt templates allow us to create dynamic prompts
    prompt = ChatPromptTemplate.from_template("Tell me a joke about {topic}")

    # We use the pipe operator (|) to chain the prompt and the LLM
    chain = prompt | llm

    try:
        response = chain.invoke({"topic": "software engineers"})
        print(f"Response: {response.content}")
    except Exception as e:
        print(f"Error during chain invocation: {e}")

if __name__ == "__main__":
    main()

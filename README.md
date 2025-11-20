# LangChain/LangGraph Learning Journey

This repository is where I'm documenting my journey as I learn and explore LangChain and LangGraph, two powerful frameworks for building applications with large language models (LLMs).

## Prerequisites

- Python 3.8+
- An OpenAI API Key

## Setup

1.  **Clone the repository:**
    ```bash
    git clone <repo_url>
    cd <repo_name>
    ```

2.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Environment Variables:**
    Create a `.env` file in the root directory and add your OpenAI API key:
    ```
    OPENAI_API_KEY=sk-your-key-here
    ```

## Repository Structure

### Foundational LangChain Concepts (`langchain_concepts/`)

-   **`01_llms_and_prompts.py`**: Getting started with LLMs (ChatOpenAI) and PromptTemplates.
-   **`02_chains.py`**: Building chains using LangChain Expression Language (LCEL).
-   **`03_rag.py`**: A simple Retrieval Augmented Generation (RAG) example using ChromaDB.
-   **`04_agents.py`**: Creating an agent that uses tools (Math functions) to solve problems.

### LangGraph for Advanced Workflows (`langgraph_workflows/`)

-   **`01_simple_graph.py`**: A basic linear graph demonstrating state passing.
-   **`02_stateful_graph.py`**: A graph with conditional routing (decision making).
-   **`03_custom_agent.py`**: A custom agent loop that uses tools and handles multi-turn interactions.

## Running the Examples

You can run any of the examples directly using python.

**Example:**

```bash
python langchain_concepts/01_llms_and_prompts.py
```

```bash
python langgraph_workflows/02_stateful_graph.py
```

## Concepts Covered

### LangChain
*   **LLMs:** Interfacing with models like GPT-3.5 and GPT-4.
*   **Prompts:** Templating inputs for LLMs.
*   **LCEL:** Composing chains declaratively.
*   **RAG:** Connecting LLMs to private data.
*   **Agents:** LLMs that use tools to take actions.

### LangGraph
*   **StateGraph:** Defining graph-based workflows.
*   **State:** Managing shared memory across nodes.
*   **Nodes & Edges:** Defining the logic and flow of the application.
*   **Conditional Edges:** Implementing decision logic and loops.

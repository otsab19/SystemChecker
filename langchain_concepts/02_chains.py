from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

def main():
    llm = ChatOpenAI(model="gpt-3.5-turbo")

    # Simple Chain using LCEL (LangChain Expression Language)
    # This replaces the legacy LLMChain
    prompt = ChatPromptTemplate.from_template("Explain {topic} in one sentence.")
    output_parser = StrOutputParser()

    chain = prompt | llm | output_parser

    print("--- Simple Chain ---")
    try:
        result = chain.invoke({"topic": "Artificial Intelligence"})
        print(result)
    except Exception as e:
        print(f"Error: {e}")

    # Sequential Chain equivalent using LCEL
    # 1. Generate a story title
    title_prompt = ChatPromptTemplate.from_template("Give me a creative title for a story about {subject}.")
    title_chain = title_prompt | llm | StrOutputParser()

    # 2. Write a story based on the title
    story_prompt = ChatPromptTemplate.from_template("Write a very short story with the title: {title}")
    story_chain = story_prompt | llm | StrOutputParser()

    # Composing the chain
    # We chain the output of the title_chain to the input of the story_chain
    from langchain_core.runnables import RunnablePassthrough

    # A more manual way to see the flow:
    # title = title_chain.invoke({"subject": "a time traveling cat"})
    # story = story_chain.invoke({"title": title})

    # But using LCEL to create a single runnable:
    overall_chain = (
        {"title": title_chain}
        | story_chain
    )

    print("\n--- Sequential Chain (LCEL) ---")
    try:
        result = overall_chain.invoke({"subject": "a time traveling cat"})
        print(result)
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()

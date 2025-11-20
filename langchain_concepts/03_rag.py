from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from dotenv import load_dotenv
import shutil

load_dotenv()

def main():
    # 1. Setup Documents
    # In a real app, you would load these from files (PDFs, etc.)
    docs = [
        Document(page_content="LangChain is a framework for developing applications powered by language models."),
        Document(page_content="LangGraph is a library for building stateful, multi-actor applications with LLMs."),
        Document(page_content="Retrieval Augmented Generation (RAG) involves retrieving relevant documents to answer a query."),
    ]

    # 2. Create Vector Store
    # We use Chroma as a local vector store.
    print("Creating vector store...")
    try:
        embeddings = OpenAIEmbeddings()
        # We use a temporary directory for the vector store or just in-memory if possible,
        # but Chroma usually persists. For this example, we'll just let it run.
        vectorstore = Chroma.from_documents(documents=docs, embedding=embeddings)
        retriever = vectorstore.as_retriever()
    except Exception as e:
        print(f"Error setting up vector store (check API key): {e}")
        return

    # 3. Setup RAG Chain
    template = """Answer the question based only on the following context:
    {context}

    Question: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)
    llm = ChatOpenAI(model="gpt-3.5-turbo")

    def format_docs(docs):
        return "\n\n".join([d.page_content for d in docs])

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # 4. Invoke
    print("\n--- RAG Query ---")
    try:
        response = rag_chain.invoke("What is LangGraph?")
        print(f"Answer: {response}")
    except Exception as e:
        print(f"Error during query: {e}")

    # Cleanup
    # shutil.rmtree("./chroma_db") # If we had specified a persist directory

if __name__ == "__main__":
    main()

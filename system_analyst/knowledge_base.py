import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# Sample knowledge base data
SAMPLE_DOCS = [
    Document(page_content="High CPU usage is often caused by background processes, antivirus scans, or infinite loops in applications. Check the process list to identify the culprit.", metadata={"topic": "cpu"}),
    Document(page_content="Low disk space can cause system instability, slow performance, and inability to save files. clear the recycle bin, delete temporary files, or uninstall unused applications.", metadata={"topic": "disk"}),
    Document(page_content="High memory usage (RAM) might be due to memory leaks, too many open applications, or heavy browser tabs. Closing unused apps usually helps.", metadata={"topic": "memory"}),
    Document(page_content="Network connectivity issues can be resolved by restarting the router, checking DNS settings, or ensuring the network adapter is enabled.", metadata={"topic": "network"}),
    Document(page_content="If the system is slow, check for thermal throttling, high resource usage, or outdated drivers.", metadata={"topic": "performance"}),
]

class SystemKnowledgeBase:
    def __init__(self):
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            # Fallback to OpenAI if Google key is missing, or raise error?
            # For now we assume the user will provide it, or we use OpenAI if available as fallback
            # But the requirement was to use Gemini.
            pass

        self.embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        self.vectorstore = Chroma.from_documents(
            documents=SAMPLE_DOCS,
            embedding=self.embeddings,
            collection_name="system_troubleshooting"
        )

    def search(self, query: str, k: int = 2) -> str:
        """Searches the knowledge base for relevant troubleshooting info."""
        results = self.vectorstore.similarity_search(query, k=k)
        return "\n\n".join([doc.page_content for doc in results])

# Singleton instance (created lazily to avoid init issues if env vars aren't set yet)
_kb_instance = None

def search_knowledge_base(query: str) -> str:
    """
    Searches the system troubleshooting knowledge base.
    Use this to look up common solutions for system problems.
    """
    global _kb_instance
    if _kb_instance is None:
        try:
            _kb_instance = SystemKnowledgeBase()
        except Exception as e:
            return f"Error initializing knowledge base: {str(e)}"

    return _kb_instance.search(query)

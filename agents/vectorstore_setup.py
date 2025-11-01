from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain.tools.retriever import create_retriever_tool
import os

def setup_vectorstore(documents, collection_name="rag-chroma-happy", model="mistral"):
    embedding = OllamaEmbeddings(model=model)
    # Define persistent directory
    
    persist_directory = "./chroma_store"

    # Check if vectorstore already exists
    def vectorstore_exists(path):
        return os.path.exists(path) and os.listdir(path)

    if vectorstore_exists(persist_directory):
        print("✅ Vectorstore found. Loading from disk...")
        vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=embedding,
            persist_directory=persist_directory
        )
    else:
        print("🚀 No vectorstore found. Creating new one...")
        
        vectorstore = Chroma.from_documents(
            documents,
            collection_name=collection_name,
            embedding=embedding,
            persist_directory=persist_directory
        )
        vectorstore.persist()
        print("✅ Vectorstore created and persisted.")

    retriever = vectorstore.as_retriever()
    retriever_tool = create_retriever_tool(
        retriever,
        name="retrieve_blog_posts",
        description="Search and return information about happiness in the blog posts.",
    )
    return retriever_tool
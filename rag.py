import time
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import chromadb
import os

llm_model_name="qwen3:0.6b"
def build_rag_index(folder="./data"):
    start_time = time.time()
    print(f"[INFO] Starting RAG index build at {time.strftime('%Y-%m-%d %H:%M:%S')}")

    # Ensure folder exists
    if not os.path.exists(folder):
        os.makedirs(folder)
        print(f"[INFO] Folder '{folder}' created.")

    # --- Configure global settings ---
    Settings.embed_model = HuggingFaceEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    Settings.llm = Ollama(
        model=llm_model_name,  # your Ollama model
        request_timeout=120                  # avoid timeout on long RAG
    )

    # --- Setup Chroma vector store ---
    client = chromadb.PersistentClient(path="chromadb_store")
    collection = client.get_or_create_collection("docs")
    vector_store = ChromaVectorStore(chroma_collection=collection)

    # If folder is empty → return empty index
    if not os.listdir(folder):
        print(f"[WARNING] Folder '{folder}' is empty. Creating EMPTY index.")
        index = VectorStoreIndex(
            [],
            vector_store=vector_store
        )
        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"[INFO] RAG Index build completed in {elapsed_time:.2f} seconds.")
        return index

    # Load documents
    docs = SimpleDirectoryReader(folder).load_data()

    # Build or update index
    index = VectorStoreIndex.from_documents(
        docs,
        vector_store=vector_store
    )

    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"[INFO] RAG Index built successfully in {elapsed_time:.2f} seconds.")
    return index


def query_rag_with_sources(index, question):
    """Query RAG index and return response with source information"""
    try:
        query_engine = index.as_query_engine(similarity_top_k=5, response_mode="tree_summarize")
        response = query_engine.query(question)

        # Extract source information from the response
        sources = []
        if hasattr(response, 'source_nodes') and response.source_nodes:
            for node in response.source_nodes:
                source_info = {
                    "content": node.node.get_content()[:500],  # First 500 chars
                    "metadata": node.node.metadata,
                    "score": node.score if hasattr(node, 'score') else None
                }
                sources.append(source_info)

        return str(response), sources
    except Exception as e:
        print(f"[ERROR] Error querying RAG: {e}")
        return "Local RAG knowledge unavailable.", []

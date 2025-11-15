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

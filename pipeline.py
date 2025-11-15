import time
from rag import build_rag_index
from crawler import crawl_url
from llama_index.core import Settings
from llama_index.llms.ollama import Ollama
import logging

llm_model_name="qwen3:0.6b"
# Initialize global LLM settings with error handling
try:
    Settings.llm = Ollama(
        model=llm_model_name,
        request_timeout=120
    )
except Exception as e:
    logging.warning(f"Ollama service not available: {e}. Using fallback.")
    Settings.llm = None


def hybrid_query(question, crawl_urls=None):
    start_time = time.time()
    print(f"[INFO] Starting query execution at {time.strftime('%Y-%m-%d %H:%M:%S')}")

    # --- Step 1: Crawl external pages if requested ---
    external_text = ""
    if crawl_urls:
        parts = []
        for url in crawl_urls:
            content = crawl_url(url)
            parts.append(f"### Source: {url}\n{content}")
        external_text = "\n\n".join(parts)

    # --- Step 2: Local RAG ---
    index = build_rag_index("./data")

    # Handle query with error handling
    try:
        query_start_time = time.time()
        rag_response = index.as_query_engine().query(question)
        query_end_time = time.time()
        rag_text = str(rag_response)
        print(f"[INFO] RAG query completed in {query_end_time - query_start_time:.2f} seconds.")
    except Exception as e:
        logging.warning(f"RAG query failed: {e}. Using fallback response.")
        rag_text = "Local RAG knowledge unavailable."

    # --- Step 3: Merge + Summarize using the LLM ---
    if Settings.llm is not None:
        prompt = f"""
        You are an expert answer synthesizer.

        The user asked:
        {question}

        ### LOCAL RAG KNOWLEDGE:
        {rag_text}

        ### EXTERNAL WEB CRAWLED INFORMATION:
        {external_text}

        Using ALL the information above, produce ONE final coherent answer.
        Make it clean, structured, and directly answer the user's question.
        """

        try:
            llm_start_time = time.time()
            final = Settings.llm.complete(prompt)
            llm_end_time = time.time()
            print(f"[INFO] LLM completion completed in {llm_end_time - llm_start_time:.2f} seconds.")
            end_time = time.time()
            print(f"[INFO] Query execution completed in {end_time - start_time:.2f} seconds total.")
            return final.text
        except Exception as e:
            logging.error(f"LLM completion failed: {e}. Returning RAG response only.")
            end_time = time.time()
            print(f"[INFO] Query execution completed in {end_time - start_time:.2f} seconds total (with LLM error).")
            return f"RAG Response: {rag_text}\n\nExternal Info: {external_text}"
    else:
        # Fallback when LLM is not available
        end_time = time.time()
        print(f"[INFO] Query execution completed in {end_time - start_time:.2f} seconds total (LLM unavailable).")
        return f"LLM service unavailable.\n\nRAG Response: {rag_text}\n\nExternal Info: {external_text}"

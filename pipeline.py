import time
import re
from rag import build_rag_index, query_rag_with_sources
from crawler import crawl_url, crawl_search_results, save_search_results_to_file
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


def extract_keywords(text, max_keywords=5):
    """Extract keywords from the query using simple text processing"""
    # Remove punctuation and convert to lowercase
    text = re.sub(r'[^\w\s]', ' ', text.lower())
    words = text.split()

    # Remove common stop words
    stop_words = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
        'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
        'should', 'may', 'might', 'must', 'can', 'this', 'that', 'these', 'those'
    }

    # Filter out stop words and short words
    keywords = [word for word in words if word not in stop_words and len(word) > 2]

    # Return the most important keywords (first few mentioned in query)
    unique_keywords = list(dict.fromkeys(keywords))  # Preserves order and removes duplicates
    return unique_keywords[:max_keywords]


def hybrid_query(question, crawl_urls=None):
    start_time = time.time()
    print(f"[INFO] Starting query execution at {time.strftime('%Y-%m-%d %H:%M:%S')}")

    # --- Step 1: Extract keywords from the query ---
    keywords = extract_keywords(question)
    print(f"[INFO] Extracted keywords: {keywords}")

    # --- Step 2: Search using keywords and save to file ---
    search_results = crawl_search_results(keywords)
    search_sources = []
    if search_results:
        search_file = save_search_results_to_file(search_results)
        # Extract source URLs from search results
        for result in search_results:
            if 'url' in result:
                search_sources.append({
                    'url': result['url'],
                    'title': result.get('title', ''),
                    'content_snippet': result.get('content', '')[:200]
                })
    else:
        search_file = None
        print("[WARNING] No search results found")

    # --- Step 3: Crawl external pages if requested ---
    external_text = ""
    external_sources = []
    if crawl_urls:
        parts = []
        for url in crawl_urls:
            content = crawl_url(url)
            parts.append(f"### Source: {url}\n{content}")
            external_sources.append({
                'url': url,
                'content_snippet': content[:500]
            })
        external_text = "\n\n".join(parts)

    # --- Step 4: Local RAG (now includes search results) ---
    index = build_rag_index("./data")  # This will now include search results if saved

    # Handle query with source information
    try:
        query_start_time = time.time()
        rag_text, rag_sources = query_rag_with_sources(index, question)
        query_end_time = time.time()
        print(f"[INFO] RAG query completed in {query_end_time - query_start_time:.2f} seconds.")
    except Exception as e:
        logging.warning(f"RAG query failed: {e}. Using fallback response.")
        rag_text = "Local RAG knowledge unavailable."
        rag_sources = []

    # --- Step 5: Merge + Summarize using the LLM ---
    if Settings.llm is not None:
        prompt = f"""
        You are an expert answer synthesizer. When providing your final answer, make sure to cite sources where the information came from.
        If the information came from search results or crawled web pages, include the source in your response like "from [source URL]".

        The user asked:
        {question}

        ### LOCAL RAG KNOWLEDGE (Source: initial knowledge):
        {rag_text}

        ### EXTERNAL WEB CRAWLED INFORMATION:
        {external_text}

        Using ALL the information above, produce ONE final coherent answer.
        Make it clean, structured, and directly answer the user's question.
        When citing information, include the source like 'from [source URL]'.
        """

        try:
            llm_start_time = time.time()
            final = Settings.llm.complete(prompt)
            llm_end_time = time.time()
            print(f"[INFO] LLM completion completed in {llm_end_time - llm_start_time:.2f} seconds.")
            end_time = time.time()
            print(f"[INFO] Query execution completed in {end_time - start_time:.2f} seconds total.")

            # Aggregate all sources
            all_sources = {
                'rag_sources': rag_sources,
                'search_sources': search_sources,
                'external_sources': external_sources
            }

            return final.text, all_sources
        except Exception as e:
            logging.error(f"LLM completion failed: {e}. Returning RAG response only.")
            end_time = time.time()
            print(f"[INFO] Query execution completed in {end_time - start_time:.2f} seconds total (with LLM error).")

            # Aggregate all sources even in error case
            all_sources = {
                'rag_sources': rag_sources,
                'search_sources': search_sources,
                'external_sources': external_sources
            }

            return f"RAG Response: {rag_text}\n\nExternal Info: {external_text}", all_sources
    else:
        # Fallback when LLM is not available
        end_time = time.time()
        print(f"[INFO] Query execution completed in {end_time - start_time:.2f} seconds total (LLM unavailable).")

        # Aggregate all sources even in fallback case
        all_sources = {
            'rag_sources': rag_sources,
            'search_sources': search_sources,
            'external_sources': external_sources
        }

        return f"LLM service unavailable.\n\nRAG Response: {rag_text}\n\nExternal Info: {external_text}", all_sources

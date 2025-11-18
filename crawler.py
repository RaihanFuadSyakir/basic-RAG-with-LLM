import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
import logging


def crawl_url(url: str) -> str:
    try:
        html = requests.get(url, timeout=10).text
        soup = BeautifulSoup(html, "html.parser")

        # Extract readable text
        paragraphs = [p.get_text() for p in soup.find_all("p")]
        content = "\n".join(paragraphs)
        # Add source attribution to the content
        return f"{content}\n\nSource: {url}"
    except Exception as e:
        return f"Error crawling {url}: {e}"


def ddgs_search(query, max_results=5):
    """Perform a search using DuckDuckGo Search (DDGS) library"""
    try:
        ddgs = DDGS()
        results = ddgs.text(query, max_results=max_results)

        formatted_results = []
        for result in results:
            formatted_results.append({
                'title': result.get('title', ''),
                'url': result.get('href', ''),
                'snippet': result.get('body', '')
            })

        print(f"[INFO] DDGS search results: {formatted_results}")
        return formatted_results
    except Exception as e:
        logging.warning(f"DDGS search failed: {e}")
        return []


def crawl_search_results(keywords, max_results=3):
    """Perform search based on keywords using DDGS and crawl relevant results"""
    search_query = " ".join(keywords)
    search_results = ddgs_search(search_query, max_results)

    crawled_contents = []
    for result in search_results:
        url = result.get('url')
        if url:
            content = crawl_url(url)
            if content and not content.startswith("Error"):
                crawled_contents.append({
                    'url': url,
                    'title': result.get('title', ''),
                    'content': content,
                    'snippet': result.get('snippet', ''),
                    'source': url  # Add source information
                })

    return crawled_contents


def save_search_results_to_file(search_results, filename="./data/search_results.txt"):
    """Save search results to a file for RAG indexing"""
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            for i, result in enumerate(search_results):
                f.write(f"### Search Result {i+1}\n")
                f.write(f"Title: {result.get('title', '')}\n")
                f.write(f"URL: {result.get('url', '')}\n")
                f.write(f"Source: {result.get('source', result.get('url', ''))}\n")  # Include source
                f.write(f"Snippet: {result.get('snippet', '')}\n")
                f.write(f"Content:\n{result.get('content', '')}\n")
                f.write("\n" + "="*50 + "\n\n")
        print(f"[INFO] Search results saved to {filename}")
        return filename
    except Exception as e:
        logging.error(f"Failed to save search results: {e}")
        return None

import time
from pipeline import hybrid_query

start_time = time.time()
print(f"[INFO] Starting test execution at {time.strftime('%Y-%m-%d %H:%M:%S')}")

# The function now returns both answer and sources
answer, sources = hybrid_query(
    "What is Steam Console Machine",
    crawl_urls=[
    ]
)

end_time = time.time()
elapsed_time = end_time - start_time
print(f"\n[INFO] Test execution completed in {elapsed_time:.2f} seconds total.")
print("\n" + "="*50)
print("ANSWER:")
print("="*50)
print(answer)
print("\n" + "="*50)
print("SOURCES:")
print("="*50)

# Display RAG sources
if sources.get('rag_sources'):
    print("\nRAG Sources:")
    for i, source in enumerate(sources['rag_sources'], 1):
        print(f"  Source {i}:")
        print(f"    Content Preview: {source.get('content', '')[:200]}...")
        print(f"    Metadata: {source.get('metadata', {})}")
        if source.get('score'):
            print(f"    Score: {source['score']}")
        print()

# Display search sources
if sources.get('search_sources'):
    print("\nSearch Sources:")
    for i, source in enumerate(sources['search_sources'], 1):
        print(f"  Source {i}:")
        print(f"    URL: {source.get('url', '')}")
        print(f"    Title: {source.get('title', '')}")
        print(f"    Snippet: {source.get('content_snippet', '')}")
        print()

# Display external sources
if sources.get('external_sources'):
    print("\nExternal Sources:")
    for i, source in enumerate(sources['external_sources'], 1):
        print(f"  Source {i}:")
        print(f"    URL: {source.get('url', '')}")
        print(f"    Content Preview: {source.get('content_snippet', '')[:200]}...")
        print()

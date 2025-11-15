import time
from pipeline import hybrid_query

start_time = time.time()
print(f"[INFO] Starting test execution at {time.strftime('%Y-%m-%d %H:%M:%S')}")

answer = hybrid_query(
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

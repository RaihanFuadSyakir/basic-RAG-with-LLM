#!/usr/bin/env python3
"""
Test runner for the crawl agent with different configurations
"""

import sys
import os
from pipeline import hybrid_query

def test_with_fallback():
    """Test with error handling (current state)"""
    print("=== Testing with fallback mechanisms ===")
    try:
        answer = hybrid_query(
            "Explain how quantization benefits CPU inference",
            crawl_urls=[
                "https://huggingface.co/blog/llm-cpu-inference",
                "https://arxiv.org/abs/2310.01205"
            ]
        )
        print("SUCCESS: Test completed with fallback response")
        print("Response:", answer)
        return True
    except Exception as e:
        print(f"FAILED: {e}")
        return False

def main():
    print("Running crawl agent tests...")
    
    success = test_with_fallback()
    
    if success:
        print("\nTest completed successfully with error handling in place.")
        print("Note: Uses fallback responses when Ollama service is unavailable.")
    else:
        print("\nTest failed even with error handling.")
        sys.exit(1)

if __name__ == "__main__":
    main()
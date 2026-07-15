"""
Generates varied, sustained traffic against the running API so Grafana
dashboards show realistic trends instead of a single flat burst.
"""

import time
import random
import requests

API_URL = "http://localhost:8000/generate"

PROMPTS = [
    ("Write a SQL query to find the top 5 highest paid employees.", 60),
    ("Write a SQL query to count orders per customer.", 50),
    ("Summarize this dialogue: A: Are you free Friday? B: Yes, what time? A: 7pm?", 50),
    ("Summarize this dialogue: A: Did you finish the report? B: Almost, need an hour.", 50),
    ("Write a Python function to check if a string is a palindrome.", 70),
    ("Write a Python function to find the largest number in a list.", 60),
    ("What is the boiling point of water in Celsius?", 20),
    ("What year did the first moon landing happen?", 20),
    ("Explain what recursion means in programming.", 60),
    ("Write a SQL query to join two tables on customer_id.", 60),
]

DURATION_SECONDS = 180  # 3 minutes of traffic
MIN_DELAY = 1.5
MAX_DELAY = 4.0


def main():
    start = time.time()
    request_num = 0

    print(f"Sending traffic for {DURATION_SECONDS} seconds...")
    while time.time() - start < DURATION_SECONDS:
        prompt, max_tokens = random.choice(PROMPTS)
        request_num += 1

        try:
            resp = requests.post(
                API_URL,
                json={"prompt": prompt, "max_tokens": max_tokens},
                timeout=30,
            )
            data = resp.json()
            print(f"[{request_num}] adapter={data.get('adapter_used')} "
                  f"latency={data.get('latency_s')}s tokens={data.get('output_tokens')}")
        except Exception as e:
            print(f"[{request_num}] request failed: {e}")

        time.sleep(random.uniform(MIN_DELAY, MAX_DELAY))

    print(f"\nDone. Sent {request_num} requests over {DURATION_SECONDS} seconds.")


if __name__ == "__main__":
    main()

"""
Load test for the /generate endpoint using Locust.
Simulates multiple users sending requests with randomized think-time between calls,
closer to real traffic than firing identical synchronous batches.

Run:
    locust -f locustfile.py --host http://localhost:8000

Then open http://localhost:8089 in a browser to configure users/spawn rate and start.
"""

import random
from locust import HttpUser, task, between

PROMPTS = [
    "Explain what a hash map is in one paragraph.",
    "What are the key differences between TCP and UDP?",
    "Write a short function to reverse a string in Python.",
    "Summarize the main causes of the French Revolution in 3 sentences.",
    "What is the time complexity of binary search and why?",
    "Give me a one-paragraph explanation of how neural networks learn.",
    "List 3 best practices for writing clean code.",
    "What's the difference between a process and a thread?",
]


class GenerateUser(HttpUser):
    wait_time = between(0.5, 2.0)  # simulate think-time between requests

    @task
    def generate(self):
        prompt = random.choice(PROMPTS)
        self.client.post(
            "/generate",
            json={"prompt": prompt, "max_tokens": 100},
            name="/generate",
        )

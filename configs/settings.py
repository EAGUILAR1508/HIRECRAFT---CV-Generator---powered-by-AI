import os

print(os.getenv("CLAUDE_API_KEY"))

if not os.getenv("CLAUDE_API_KEY"):
    raise ValueError("Missing API key")
"""Manual check that the Groq key works. Run: python research/groq_connection_test.py"""

import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
response = client.chat.completions.create(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    messages=[{"role": "user", "content": "Say: Groq connected successfully!"}],
)
print(response.choices[0].message.content)

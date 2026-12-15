"""Minimal quickstart showing how to send a single prompt to Google Gemini.

Requires GOOGLE_API_KEY in .env.
"""

from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client()

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Explain RAG in one simple sentence."
)

print(response.text)
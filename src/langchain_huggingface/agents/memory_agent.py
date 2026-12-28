
"""Compares a stateless LangChain agent with a stateful LangGraph InMemorySaver agent.

Requires GOOGLE_API_KEY in .env. Run: uv run src/langchain_huggingface/agents/memory_agent.py
"""

import urllib.error
import urllib.request

from dotenv import load_dotenv
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()


@tool
def fetch_text_from_url(url: str) -> str:
    """Fetch the document text from a given URL."""

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; quickstart-research/1.0)"
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()

    except urllib.error.URLError as error:
        return f"Fetch failed: {error}"

    text = raw.decode("utf-8", errors="replace")

    return text[:15000]


model = init_chat_model(
    "gemini-3.5-flash-lite",
    model_provider="google-genai",
    timeout=500,
    max_tokens=25000,
    streaming=True,
)


normal_agent = create_agent(
    model=model,
    tools=[fetch_text_from_url],
    system_prompt=(
        "You are a helpful research assistant. "
        "Use fetch_text_from_url when the user provides an article URL. "
        "Explain the retrieved content clearly."
    ),
)


checkpointer = InMemorySaver()

memory_agent = create_agent(
    model=model,
    tools=[fetch_text_from_url],
    system_prompt=(
        "You are a helpful assistant. "
        "Remember useful information from previous messages "
        "in the same conversation."
    ),
    checkpointer=checkpointer,
)


def main() -> None:
    """Compare stateless and memory-backed agent responses across two turns."""
    print("\n========== NORMAL AGENT ==========")

    normal_result1 = normal_agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "My name is Arun. I am learning LangChain."
                }
            ]
        }
    )

    normal_result2 = normal_agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "What am I learning?"
                }
            ]
        }
    )

    print("\nNormal Agent - First Response:")
    print(normal_result1["messages"][-1].content)

    print("\nNormal Agent - Second Response:")
    print(normal_result2["messages"][-1].content)

    print("\n========== MEMORY AGENT ==========")

    memory_result1 = memory_agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "My name is Arun. I am learning LangChain."
                }
            ]
        },
        config={
            "configurable": {
                "thread_id": "learning-session-1"
            }
        }
    )

    memory_result2 = memory_agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "What am I learning?"
                }
            ]
        },
        config={
            "configurable": {
                "thread_id": "learning-session-1"
            }
        }
    )

    print("\nMemory Agent - First Response:")
    print(memory_result1["messages"][-1].content)

    print("\nMemory Agent - Second Response:")
    print(memory_result2["messages"][-1].content)


if __name__ == "__main__":
    main()

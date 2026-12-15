
"""Supervisor multi-agent workflow coordinating Research and Summary sub-agents.

Demonstrates structured Pydantic outputs and delegating work via LangChain tools.
Requires GOOGLE_API_KEY in .env. Run: uv run src/langchain_huggingface/agents/multi_agent.py
"""

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

load_dotenv()


# --------------------------------------------------
# 1. Initialize Gemini Model
# --------------------------------------------------

model = init_chat_model(
    "gemini-3.5-flash-lite",
    model_provider="google-genai",
    timeout=500,
    max_tokens=25000,
)


# --------------------------------------------------
# 2. Define Structured Output Schemas
# --------------------------------------------------

class ResearchOutput(BaseModel):
    """Structured output returned by the Research sub-agent."""

    topic: str = Field(description="The research topic")
    explanation: str = Field(description="Detailed explanation of the topic")
    key_points: list[str] = Field(
        description="Important points about the topic"
    )
    examples: list[str] = Field(
        description="Practical examples"
    )


class SummaryOutput(BaseModel):
    """Structured output returned by the Summary sub-agent."""

    topic: str = Field(description="The topic being summarized")
    summary: str = Field(description="A concise summary")
    key_takeaways: list[str] = Field(
        description="The most important takeaways"
    )


class FinalOutput(BaseModel):
    """Final structured answer returned by the Supervisor agent."""

    topic: str = Field(description="The user's requested topic")
    final_answer: str = Field(description="The final response")
    key_takeaways: list[str] = Field(
        description="Important points for the user"
    )


# --------------------------------------------------
# 3. Create Research Agent
# --------------------------------------------------

research_agent = create_agent(
    model=model,
    tools=[],
    response_format=ResearchOutput,
    system_prompt="""
    You are a Research Agent.

    Your responsibility is to research the given topic
    and provide detailed information.

    Include:
    - Topic
    - Detailed explanation
    - Key points
    - Practical examples

    Return the information using the required structured format.
    """
)


# --------------------------------------------------
# 4. Create Summary Agent
# --------------------------------------------------

summary_agent = create_agent(
    model=model,
    tools=[],
    response_format=SummaryOutput,
    system_prompt="""
    You are a Summary Agent.

    Your responsibility is to summarize the information
    provided by the Research Agent.

    Provide:
    - Topic
    - Concise summary
    - Key takeaways

    Return the result using the required structured format.
    """
)


# --------------------------------------------------
# 5. Create Research Tool
# --------------------------------------------------

@tool
def research_tool(topic: str) -> str:
    """Delegate a topic to the Research Agent."""

    result = research_agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": f"Research this topic: {topic}"
            }
        ]
    })

    structured_result = result["structured_response"]

    return structured_result.model_dump_json(indent=2)


# --------------------------------------------------
# 6. Create Summary Tool
# --------------------------------------------------

@tool
def summary_tool(information: str) -> str:
    """Delegate information to the Summary Agent."""

    result = summary_agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": f"Summarize this information: {information}"
            }
        ]
    })

    structured_result = result["structured_response"]

    return structured_result.model_dump_json(indent=2)


# --------------------------------------------------
# 7. Create Supervisor Agent
# --------------------------------------------------

supervisor_agent = create_agent(
    model=model,
    tools=[
        research_tool,
        summary_tool
    ],
    response_format=FinalOutput,
    system_prompt="""
    You are a Supervisor Agent.

    You coordinate the Research Agent and Summary Agent.

    Follow these steps:

    1. Understand the user's request.
    2. Call research_tool to research the topic.
    3. Pass the research output to summary_tool.
    4. Use the summary output to prepare the final answer.

    Do not skip the specialist agents.

    Return the final result using the required structured format.
    """
)


# --------------------------------------------------
# 8. Execute Supervisor Agent
# --------------------------------------------------

if __name__ == "__main__":

    result = supervisor_agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": "who is joseph vijay."
            }
        ]
    })

    print("\n----- STRUCTURED FINAL RESPONSE -----\n")

    final_result = result["structured_response"]

    print(final_result.model_dump_json(indent=2))

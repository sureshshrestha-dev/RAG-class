import os
from typing import Any

from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.groq import Groq
from pydantic import BaseModel

from src.utils.tools import math_tools

load_dotenv()

router = APIRouter(prefix="/agent", tags=["agent"])

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful math assistant. Use the available math tools "
    "(simplify_math, AddTool, MulTool) to evaluate and simplify expressions accurately."
)


def get_llm() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY is not set .",
        )
    model = os.getenv("GROQ_MODEL").strip()
    return Groq(model=model, api_key=api_key)


def get_math_agent(
    system_prompt: str | None = None,
    llm: Groq | None = None,
) -> FunctionAgent:
    return FunctionAgent(
        tools=math_tools,
        llm= get_llm(),
        system_prompt= DEFAULT_SYSTEM_PROMPT,
    )


class AgentQueryRequest(BaseModel):
    query: str


class ToolCallInfo(BaseModel):
    tool_name: str
    arguments: dict[str, Any]
    output: str


class StructuredAnswer(BaseModel):
    answer: str
    reasoning: str


class AgentQueryResponse(BaseModel):
    answer: str
    reasoning: str
    tool_calls: list[ToolCallInfo]



@router.post("/query", response_model=AgentQueryResponse)
async def query_agent(body: AgentQueryRequest):
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    try:
        llm = get_llm()
        agent = get_math_agent( llm=llm)
        result = await agent.run(user_msg=body.query)

        tool_calls = [
            ToolCallInfo(
                tool_name=tc.tool_name,
                arguments=tc.tool_kwargs,
                output=str(tc.tool_output.content),
            )
            for tc in (result.tool_calls or [])
        ]

        raw_answer = str(result.response.content or "")

        structured_llm = llm.as_structured_llm(StructuredAnswer)
        prompt = (
            f"Query: {body.query}\n"
            f"Tool-verified calculation: {raw_answer}\n"
            "Return the final concise answer and step-by-step reasoning."
        )
        out = await structured_llm.acomplete(prompt)
        return AgentQueryResponse(
            answer=out.raw.answer,
            reasoning=out.raw.reasoning,
            tool_calls=tool_calls,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Agent execution error: {exc}") from exc

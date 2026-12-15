import os
from typing import Any

from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt
from pydantic import BaseModel

load_dotenv()

router = APIRouter(prefix="/langgraph", tags=["langgraph"])

checkpointer = InMemorySaver()
_agent: Any = None


@tool
def send_email(to: str, body: str) -> str:
    """Send an email."""
    decision = interrupt({"action": "send_email", "to": to, "body": body})
    if str(decision).strip().lower() != "yes":
        return "Email cancelled by the human."
    return f"Email sent to {to}."


def get_llm() -> ChatGroq:
    """Create a ChatGroq client from environment variables."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY is not set.",
        )
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
    return ChatGroq(model=model, api_key=api_key, temperature=0)


def get_agent() -> Any:
    """Return the singleton LangGraph agent backed by the module checkpointer."""
    global _agent
    if _agent is None:
        _agent = create_agent(
            model=get_llm(),
            tools=[send_email],
            system_prompt="You are a helpful assistant.",
            checkpointer=checkpointer,
        )
    return _agent


class ChatReq(BaseModel):
    thread_id: str
    message: str


class ResumeReq(BaseModel):
    thread_id: str
    decision: str


def format_result(result: dict[str, Any]) -> dict[str, Any]:
    """Format an agent invocation result for normal completion or HITL interrupt."""
    if result.get("__interrupt__"):
        return {
            "status": "waiting_for_approval",
            "pending": [i.value for i in result["__interrupt__"]],
        }
    return {"status": "done", "reply": result["messages"][-1].content}


@router.post("/chat")
async def chat(req: ChatReq) -> dict[str, Any]:
    """Send a chat message to the LangGraph agent for a given thread_id."""
    if not req.thread_id.strip():
        raise HTTPException(status_code=400, detail="thread_id cannot be empty.")
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    try:
        agent = get_agent()
        config = {"configurable": {"thread_id": req.thread_id}}
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": req.message}]},
            config,
        )
        return format_result(result)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Agent execution error: {exc}") from exc


@router.post("/resume")
async def resume(req: ResumeReq) -> dict[str, Any]:
    """Resume a paused LangGraph thread after human approval or rejection."""
    if not req.thread_id.strip():
        raise HTTPException(status_code=400, detail="thread_id cannot be empty.")
    if not req.decision.strip():
        raise HTTPException(status_code=400, detail="decision cannot be empty.")

    try:
        agent = get_agent()
        config = {"configurable": {"thread_id": req.thread_id}}
        result = await agent.ainvoke(Command(resume=req.decision), config)
        return format_result(result)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Agent execution error: {exc}") from exc

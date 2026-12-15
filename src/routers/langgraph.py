"""
Multi-agent HANDOFF demo (swarm style) with human-in-the-loop.

Agents:
  triage_agent : receptionist, only routes. Never does the work itself.
  email_agent  : can send email (needs human approval via interrupt)
  math_agent   : can multiply numbers

Handoff = a tool that returns Command(goto=<other agent>, graph=Command.PARENT).
The parent graph remembers `active_agent` in the checkpointer, so the next
user message goes straight to whichever agent last had the conversation.
"""

import os
from typing import Annotated, Any

from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException
from langchain.agents import create_agent
from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import InjectedState
from langgraph.types import Command, interrupt
from pydantic import BaseModel

load_dotenv()

router = APIRouter(prefix="/langgraph", tags=["langgraph"])

checkpointer = InMemorySaver()
_graph: Any = None


# --------------------------------------------------------------------------
# 1. Parent state: normal messages + who is currently talking to the user
# --------------------------------------------------------------------------
class SwarmState(MessagesState):
    active_agent: str


# --------------------------------------------------------------------------
# 2. Handoff tool factory
# --------------------------------------------------------------------------
def make_handoff_tool(agent_name: str, description: str):
    """Create a tool that transfers the conversation to `agent_name`."""
    tool_name = f"transfer_to_{agent_name}"

    @tool(tool_name, description=description)
    def handoff(
        state: Annotated[dict, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> Command:
        # Every tool call must be answered with a ToolMessage, otherwise the
        # next agent sees a dangling tool call and the model API errors out.
        tool_msg = ToolMessage(
            content=f"Handed off to {agent_name}",
            name=tool_name,
            tool_call_id=tool_call_id,
        )
        return Command(
            goto=agent_name,  # run this node next
            graph=Command.PARENT,  # ...in the PARENT graph, not inside this agent
            update={
                "messages": state["messages"] + [tool_msg],
                "active_agent": agent_name,  # remembered for the next user message
            },
        )

    return handoff


to_triage = make_handoff_tool(
    "triage_agent",
    "Hand back to the receptionist when your task is done or the request is outside your skill.",
)
to_email = make_handoff_tool(
    "email_agent",
    "Hand off to the email specialist for anything about sending emails.",
)
to_math = make_handoff_tool(
    "math_agent",
    "Hand off to the math specialist for calculations.",
)


# --------------------------------------------------------------------------
# 3. Normal tools (the email one pauses for human approval)
# --------------------------------------------------------------------------
@tool
def send_email(to: str, body: str) -> str:
    """Send an email."""
    decision = interrupt({"action": "send_email", "to": to, "body": body})
    if str(decision).strip().lower() != "yes":
        return "Email cancelled by the human."
    return f"Email sent to {to}."


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


# --------------------------------------------------------------------------
# 4. Build the graph
# --------------------------------------------------------------------------
def get_llm() -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY is not set.")
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
    return ChatGroq(model=model, api_key=api_key, temperature=0)


def get_graph() -> Any:
    global _graph
    if _graph is not None:
        return _graph

    llm = get_llm()

    triage_agent = create_agent(
        model=llm,
        tools=[to_email, to_math],
        name="triage_agent",
        system_prompt=(
            "You are a receptionist. Never do tasks yourself. "
            "Emails -> transfer_to_email_agent. Calculations -> transfer_to_math_agent. "
            "For greetings or small talk, reply briefly yourself."
        ),
    )
    email_agent = create_agent(
        model=llm,
        tools=[send_email, to_triage],
        name="email_agent",
        system_prompt=(
            "You are the email specialist. Use send_email to send emails. "
            "When done, or if the user asks for something that is not email, "
            "call transfer_to_triage_agent."
        ),
    )
    math_agent = create_agent(
        model=llm,
        tools=[multiply, to_triage],
        name="math_agent",
        system_prompt=(
            "You are the math specialist. Use multiply for multiplication. "
            "When done, or if the user asks for something that is not math, "
            "call transfer_to_triage_agent."
        ),
    )

    agent_names = ["triage_agent", "email_agent", "math_agent"]

    builder = StateGraph(SwarmState)
    builder.add_node("triage_agent", triage_agent)
    builder.add_node("email_agent", email_agent)
    builder.add_node("math_agent", math_agent)

    # Each new user message starts at whichever agent was active last
    # (default: triage). This is what makes the handoff "stick".
    builder.add_conditional_edges(
        START,
        lambda state: state.get("active_agent") or "triage_agent",
        agent_names,
    )

    # Only the PARENT gets the checkpointer; sub-agents inherit it.
    # That is why interrupt() inside a sub-agent's tool still works.
    _graph = builder.compile(checkpointer=checkpointer)
    return _graph


# --------------------------------------------------------------------------
# 5. API (same two endpoints as before)
# --------------------------------------------------------------------------
class ChatReq(BaseModel):
    thread_id: str
    message: str


class ResumeReq(BaseModel):
    thread_id: str
    decision: str


def handoff_trail(messages: list) -> list[str]:
    """Collect every handoff in the thread so students can SEE the routing."""
    return [
        m.content
        for m in messages
        if isinstance(m, ToolMessage) and (m.name or "").startswith("transfer_to_")
    ]


def format_result(result: dict[str, Any]) -> dict[str, Any]:
    base = {
        "active_agent": result.get("active_agent", "triage_agent"),
        "handoffs": handoff_trail(result.get("messages", [])),
    }
    if result.get("__interrupt__"):
        return {
            "status": "waiting_for_approval",
            "pending": [i.value for i in result["__interrupt__"]],
            **base,
        }
    return {"status": "done", "reply": result["messages"][-1].content, **base}


@router.post("/chat")
async def chat(req: ChatReq) -> dict[str, Any]:
    if not req.thread_id.strip():
        raise HTTPException(status_code=400, detail="thread_id cannot be empty.")
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="message cannot be empty.")
    try:
        graph = get_graph()
        config = {"configurable": {"thread_id": req.thread_id}}
        result = await graph.ainvoke(
            {"messages": [{"role": "user", "content": req.message}]}, config
        )
        return format_result(result)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Agent execution error: {exc}") from exc


@router.post("/resume")
async def resume(req: ResumeReq) -> dict[str, Any]:
    if not req.thread_id.strip():
        raise HTTPException(status_code=400, detail="thread_id cannot be empty.")
    if not req.decision.strip():
        raise HTTPException(status_code=400, detail="decision cannot be empty.")
    try:
        graph = get_graph()
        config = {"configurable": {"thread_id": req.thread_id}}
        result = await graph.ainvoke(Command(resume=req.decision), config)
        return format_result(result)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Agent execution error: {exc}") from exc
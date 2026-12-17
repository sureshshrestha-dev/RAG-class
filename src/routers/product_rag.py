"""
Product AI RAG System (3-agent LangGraph handoff architecture).

Agents:
  1. supervisor_agent : Analyzes chat history and intent, hands off to search or ticket agent.
  2. search_agent     : Hybrid Qdrant search (dense + sparse + metadata filtering) & not-found tool.
  3. ticket_agent     : Creates booking and cancellation/refund tickets with contact number + issue summary.
"""

from numpy import save
from datetime import datetime, timezone
import hmac
import logging
import os
from typing import Annotated, Any, Literal, NotRequired

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from langchain.agents import AgentState, create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from pydantic import BaseModel

from pymongo.errors import PyMongoError

from src.core.db import db
from src.utils.auth import (
    authenticate_user,
    create_access_token,
    get_current_user,
    register_user,
    require_human_agent,
)
from src.utils.chat_store import (
    append_human_reply,
    append_turn,
    create_thread,
    delete_user_threads,
    get_thread,
    get_user_past_messages,
)
from src.utils.guardrails import (
    MAX_UPLOAD_BYTES,
    RateLimiter,
    apply_output_guardrails,
    check_input_guardrails,
)
from src.utils.llm import get_llm
from src.utils.rag_eval import evaluate_generation, evaluate_retrieval
from src.utils.sample_data import ingest_file_bytes, ingest_raw_text, seed_knowledge
from src.utils.tools import (
    TICKETS,
    UNANSWERED_QUERIES,
    create_booking_ticket,
    create_refund_ticket,
    information_not_found,
    search_knowledge,
)

router = APIRouter(prefix="/product-rag", tags=["product-rag"])
logger = logging.getLogger(__name__)

_chat_limiter = RateLimiter(max_requests=30, window_seconds=60)
_token_limiter = RateLimiter(max_requests=20, window_seconds=60)
_ingest_limiter = RateLimiter(max_requests=20, window_seconds=60)

checkpointer = InMemorySaver()
_graph: Any = None


class ProductRAGState(AgentState):
    active_agent: NotRequired[str]
    needs_human: NotRequired[bool]
    user_id: NotRequired[str | None]
    thread_id: NotRequired[str | None]


def make_handoff_tool(agent_name: str, description: str):
    """Create a handoff tool that transfers control to `agent_name` in the parent graph."""
    tool_name = f"transfer_to_{agent_name}"

    @tool(tool_name, description=description)
    def handoff(
        state: Annotated[dict, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> Command:
        tool_msg = ToolMessage(
            content=f"Handed off to {agent_name}",
            name=tool_name,
            tool_call_id=tool_call_id,
        )
        return Command(
            goto=agent_name,
            graph=Command.PARENT,
            update={
                "messages": state["messages"] + [tool_msg],
                "active_agent": agent_name,
            },
        )

    return handoff


to_supervisor = make_handoff_tool(
    "supervisor_agent",
    "Hand back to the supervisor when the user changes topic or your task is complete.",
)
to_search = make_handoff_tool(
    "search_agent",
    "Hand off to the search specialist for company info, policies, FAQs, products, or uploaded documents.",
)
to_ticket = make_handoff_tool(
    "ticket_agent",
    "Hand off to the ticket specialist for product bookings, cancellations, refunds, or human callback.",
)


def get_graph() -> Any:
    """Build and cache the 3-agent Product AI RAG graph."""
    global _graph
    if _graph is not None:
        return _graph

    llm = get_llm(temperature=0)

    supervisor_agent = create_agent(
        model=llm,
        tools=[to_search, to_ticket],
        name="supervisor_agent",
        state_schema=ProductRAGState,
        system_prompt=(
            "You are the supervisor agent for an all-rounder customer support AI system. "
            "Analyze the full chat history and the user's latest intent, then route the request:\n"
            "- Questions about the company, store hours/locations, policies (returns, shipping, warranty), "
            "FAQs, products, prices, or any uploaded documents -> call transfer_to_search_agent.\n"
            "- Bookings, reservations, cancellations, refunds, or requests for a human callback "
            "-> call transfer_to_ticket_agent.\n"
            "- Simple greetings (like 'hi' or 'hello') -> reply briefly and ask how you can help.\n"
            "Never answer knowledge questions or create tickets yourself."
        ),
    )

    search_agent = create_agent(
        model=llm,
        tools=[search_knowledge, information_not_found, to_supervisor, to_ticket],
        name="search_agent",
        state_schema=ProductRAGState,
        system_prompt=(
            "You are the knowledge search specialist. Always call search_knowledge to look up information "
            "in Qdrant before answering. Pass doc_type (about, policy, product, faq, general), source, "
            "or keyword filters when helpful.\n"
            "STRICT RULES:\n"
            "1. Only state facts present in the search_knowledge output. Never invent or guess information.\n"
            "2. If a filtered search returns NO_RESULTS_FOUND, try one broader search without filters; "
            "if the knowledge base still does not contain the answer to the user's question, call "
            "information_not_found immediately. Do NOT apologize or make up an answer.\n"
            "3. If the user wants to book an item, cancel an order, or request a refund, call transfer_to_ticket_agent."
        ),
    )
   
    ticket_agent = create_agent(
        model=llm,
        tools=[create_booking_ticket, create_refund_ticket, to_supervisor, to_search],
        name="ticket_agent",
        state_schema=ProductRAGState,
        system_prompt=(
            "You are the ticket specialist. You handle:\n"
            "- Booking requests -> create_booking_ticket\n"
            "- Cancellation or refund requests -> create_refund_ticket\n\n"
            "RULES:\n"
            "1. Check chat history for the user's contact/phone number. If missing, politely ask for "
            "their contact number before calling any ticket tool.\n"
            "2. Generate a clear, concise issue_description summarizing the user's booking, cancellation, "
            "or refund request from the chat history.\n"
            "3. If the user switches to asking about product info, call transfer_to_search_agent."
        ),
    )

    agent_names = ["supervisor_agent", "search_agent", "ticket_agent"]

    builder = StateGraph(ProductRAGState)
    builder.add_node("supervisor_agent", supervisor_agent)
    builder.add_node("search_agent", search_agent)
    builder.add_node("ticket_agent", ticket_agent)

    builder.add_conditional_edges(
        START,
        lambda state: "supervisor_agent" if state.get("needs_human") else (state.get("active_agent") or "supervisor_agent"),
        agent_names,
    )

    _graph = builder.compile(checkpointer=checkpointer)
    return _graph


class RegisterRequest(BaseModel):
    user_id: str
    password: str


class TokenRequest(BaseModel):
    user_id: str
    password: str = ""
    role: Literal["user", "agent", "admin"] = "user"
    admin_key: str | None = None


class ChatRequest(BaseModel):
    message: str
    thread_id: str | None = None


class SeedRequest(BaseModel):
    force: bool = False


class HumanReplyRequest(BaseModel):
    message: str


class UpdateTicketRequest(BaseModel):
    status: Literal["open", "in_progress", "resolved", "closed"]
    resolution_note: str = ""


def _handoff_trail(messages: list) -> list[str]:
    return [
        m.content
        for m in messages
        if isinstance(m, ToolMessage) and (m.name or "").startswith("transfer_to_")
    ]


def _format_result(result: dict[str, Any], thread_id: str) -> dict[str, Any]:
    needs_human = bool(result.get("needs_human", False))
    last_content = result["messages"][-1].content if result.get("messages") else ""
    reply = "" if needs_human else last_content

    return {
        "thread_id": thread_id,
        "status": "needs_human" if needs_human else "done",
        "reply": reply,
        "needs_human": needs_human,
        "active_agent": result.get("active_agent", "supervisor_agent"),
        "handoffs": _handoff_trail(result.get("messages", [])),
    }


@router.post("/auth/register", status_code=201)
async def register(req: RegisterRequest, request: Request) -> dict[str, Any]:
    """Register a user account with PBKDF2-hashed password and return a Bearer token."""
    client_ip = request.client.host if request.client else "unknown"
    if not _token_limiter.allow(client_ip):
        raise HTTPException(status_code=429, detail="Too many requests. Try again shortly.")

    user = await register_user(user_id=req.user_id, password=req.password)
    token = create_access_token(user_id=user["user_id"], role="user")
    return {
        "access_token": token,
        "token_type": "bearer",
        "user_id": user["user_id"],
        "role": "user",
    }


@router.post("/auth/token")
async def issue_token(req: TokenRequest, request: Request) -> dict[str, Any]:
    """Authenticate a user (password) or staff member (ADMIN_API_KEY) and return a JWT."""
    client_ip = request.client.host if request.client else "unknown"
    if not _token_limiter.allow(client_ip):
        raise HTTPException(status_code=429, detail="Too many token requests. Try again shortly.")

    clean_user_id = req.user_id.strip()
    if not clean_user_id:
        raise HTTPException(status_code=400, detail="user_id cannot be empty.")

    if req.role in ("agent", "admin"):
        configured_admin_key = os.getenv("ADMIN_API_KEY")
        if not configured_admin_key or not req.admin_key or not hmac.compare_digest(req.admin_key, configured_admin_key):
            raise HTTPException(status_code=403, detail="Invalid or missing admin_key for staff role.")
        role = req.role
    else:
        auth_user = await authenticate_user(clean_user_id, req.password)
        role = auth_user["role"]

    token = create_access_token(user_id=clean_user_id, role=role)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user_id": clean_user_id,
        "role": role,
    }


@router.post("/seed")
def seed_knowledge_base(
    body: SeedRequest | None = None,
    _staff: dict = Depends(require_human_agent),
) -> dict[str, Any]:
    """Seed all .md, .txt, and .pdf files from src/knowledge/ into Qdrant."""
    force = body.force if body else False
    return seed_knowledge(force=force)


@router.post("/ingest")
async def ingest(
    file: UploadFile | None = File(default=None),
    title: str | None = Form(default=None),
    content: str | None = Form(default=None),
    doc_type: str | None = Form(default=None),
    is_markdown: bool = Form(default=True),
    staff: dict = Depends(require_human_agent),
) -> dict[str, Any]:
    """Ingest either a .md/.txt/.pdf file OR raw text/Markdown into Qdrant."""
    if not _ingest_limiter.allow(staff["user_id"]):
        raise HTTPException(status_code=429, detail="Ingestion rate limit exceeded.")

    if file is not None and file.filename:
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds 5 MB limit.")
        try:
            return ingest_file_bytes(filename=file.filename, data=data, doc_type=doc_type)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if title and title.strip() and content and content.strip():
        try:
            return ingest_raw_text(
                title=title,
                content=content,
                doc_type=doc_type or "general",
                is_markdown=is_markdown,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    raise HTTPException(
        status_code=400,
        detail="Provide either a file (.md, .txt, .pdf) or both title and content.",
    )


@router.post("/chat")
async def chat(
    req: ChatRequest,
    current_user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """Send a message to the 3-agent Product AI RAG system (authenticated via JWT)."""
    if not _chat_limiter.allow(current_user["user_id"]):
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Please wait a minute.")

    if not req.message.strip():
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    guard = check_input_guardrails(req.message)
    if not guard["allowed"]:
        return {
            "thread_id": req.thread_id,
            "status": "blocked",
            "reply": guard["reply"],
            "needs_human": False,
            "blocked_reason": guard["reason"],
            "pii_masked": [],
            "active_agent": "guardrail",
            "handoffs": [],
        }

    sanitized_message = guard["sanitized_message"]
    user_id = current_user["user_id"]
    requested_thread = req.thread_id.strip() if req.thread_id and req.thread_id.strip() else None

    if requested_thread is None:
        thread_id = await create_thread(user_id=user_id)
        existing_thread = None
    else:
        existing_thread = await get_thread(requested_thread)
        if existing_thread is None:
            raise HTTPException(
                status_code=404,
                detail="Thread not found. Omit thread_id to start a new conversation.",
            )
        owner = existing_thread.get("user_id")
        if owner is not None and owner != user_id:
            raise HTTPException(
                status_code=403,
                detail="Thread belongs to a different user.",
            )
        thread_id = requested_thread

    try:
        graph = get_graph()
        config = {"configurable": {"thread_id": thread_id}}

        # Load prior messages either from this thread (on restart) or from the user's past threads.
        input_messages: list[dict[str, str]] = []
        if existing_thread is None and user_id is not None:
            input_messages.extend(
                await get_user_past_messages(user_id=user_id, exclude_thread_id=thread_id)
            )
        elif existing_thread and await checkpointer.aget(config) is None:
            for msg in existing_thread.get("messages", []):
                if msg.get("content"):
                    input_messages.append({"role": msg["role"], "content": msg["content"]})

        input_messages.append({"role": "user", "content": sanitized_message})

        graph_input: dict[str, Any] = {
            "messages": input_messages,
            "needs_human": False,
            "user_id": user_id,
            "thread_id": thread_id,
        }
        if existing_thread and await checkpointer.aget(config) is None:
            graph_input["active_agent"] = (
                "supervisor_agent"
                if existing_thread.get("needs_human")
                else existing_thread.get("active_agent", "supervisor_agent")
            )

        result = await graph.ainvoke(graph_input, config)
        formatted = _format_result(result, thread_id=thread_id)
        safe_reply, out_pii = apply_output_guardrails(formatted["reply"])
        formatted["reply"] = safe_reply
        formatted["pii_masked"] = sorted(set(guard["pii_detected"] + out_pii))

        await append_turn(
            thread_id=thread_id,
            user_message=sanitized_message,
            reply=safe_reply,
            active_agent=formatted["active_agent"],
            needs_human=formatted["needs_human"],
        )
        return formatted
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Agent execution error for thread_id=%s", thread_id)
        raise HTTPException(
            status_code=502,
            detail="Agent execution failed. Please try again later.",
        ) from exc


@router.get("/threads/{thread_id}")
async def get_thread_history(
    thread_id: str,
    current_user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """Return a saved conversation thread (owner or staff only)."""
    thread = await get_thread(thread_id)
    if thread is None:
        raise HTTPException(status_code=404, detail="Thread not found.")
    if current_user["role"] not in ("agent", "admin") and thread.get("user_id") != current_user["user_id"]:
        raise HTTPException(status_code=403, detail="Access denied for this thread.")
    return thread


@router.post("/threads/{thread_id}/human-reply")
async def human_takeover_reply(
    thread_id: str,
    req: HumanReplyRequest,
    staff: dict = Depends(require_human_agent),
) -> dict[str, Any]:
    """Allow a human agent to reply into a needs_human thread and resume conversation."""
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    updated = await append_human_reply(
        thread_id=thread_id,
        message=req.message.strip(),
        agent_id=staff["user_id"],
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Thread not found.")

    config = {"configurable": {"thread_id": thread_id}}
    if await checkpointer.aget(config) is not None:
        graph = get_graph()
        await graph.aupdate_state(
            config,
            {
                "messages": [AIMessage(content=req.message.strip())],
                "needs_human": False,
                "active_agent": "supervisor_agent",
            },
        )

    for item in UNANSWERED_QUERIES:
        if item.get("thread_id") == thread_id:
            item["status"] = "resolved"
    if db.db is not None:
        try:
            await db.db["unanswered_queries"].update_many(
                {"thread_id": thread_id},
                {"$set": {"status": "resolved"}},
            )
        except PyMongoError:
            pass

    return {
        "thread_id": thread_id,
        "status": "resolved",
        "needs_human": False,
        "reply": updated["messages"][-1]["content"],
        "agent": f"human:{staff['user_id']}",
    }


@router.get("/tickets")
async def list_tickets(
    user_id: str | None = None,
    current_user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """Return tickets. Users see only their own; staff can view all or filter by user_id."""
    is_staff = current_user["role"] in ("agent", "admin")
    requested_user = user_id.strip() if user_id and user_id.strip() else None

    if not is_staff:
        if requested_user and requested_user != current_user["user_id"]:
            raise HTTPException(status_code=403, detail="Cannot view another user's tickets.")
        target_user: str | None = current_user["user_id"]
    else:
        target_user = requested_user

    query = {"user_id": target_user} if target_user is not None else {}

    if db.db is not None:
        try:
            docs = await db.db["tickets"].find(query, {"_id": 0}).to_list(length=500)
            return {"user_id": target_user, "count": len(docs), "tickets": docs}
        except PyMongoError:
            pass

    tickets = (
        [t for t in TICKETS if t.get("user_id") == target_user]
        if target_user is not None
        else TICKETS
    )
    return {"user_id": target_user, "count": len(tickets), "tickets": tickets}


@router.patch("/tickets/{ticket_id}")
async def update_ticket_status(
    ticket_id: str,
    req: UpdateTicketRequest,
    staff: dict = Depends(require_human_agent),
) -> dict[str, Any]:
    """Update a ticket's status (open -> in_progress -> resolved/closed)."""
    now = datetime.now(timezone.utc).isoformat()
    updated_ticket = None

    for ticket in TICKETS:
        if ticket.get("ticket_id") == ticket_id:
            ticket["status"] = req.status
            if req.resolution_note.strip():
                ticket["resolution_note"] = req.resolution_note.strip()
            ticket["updated_by"] = staff["user_id"]
            ticket["updated_at"] = now
            updated_ticket = ticket
            break

    if db.db is not None:
        try:
            update_fields: dict[str, Any] = {
                "status": req.status,
                "updated_by": staff["user_id"],
                "updated_at": now,
            }
            if req.resolution_note.strip():
                update_fields["resolution_note"] = req.resolution_note.strip()
            res = await db.db["tickets"].find_one_and_update(
                {"ticket_id": ticket_id},
                {"$set": update_fields},
                projection={"_id": 0},
                return_document=True,
            )
            if res is not None:
                updated_ticket = res
        except PyMongoError:
            pass

    if updated_ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found.")
    return updated_ticket


@router.get("/unanswered")
async def list_unanswered_queries(
    status: Literal["pending", "resolved"] | None = None,
    _staff: dict = Depends(require_human_agent),
) -> dict[str, Any]:
    """Return queries flagged via information_not_found for human follow-up."""
    query = {"status": status} if status else {}
    if db.db is not None:
        try:
            docs = await db.db["unanswered_queries"].find(query, {"_id": 0}).to_list(length=500)
            return {"count": len(docs), "queries": docs}
        except PyMongoError:
            pass

    items = [q for q in UNANSWERED_QUERIES if q.get("status", "pending") == status] if status else UNANSWERED_QUERIES
    return {"count": len(items), "queries": items}


@router.delete("/users/{user_id}")
async def delete_user_data(
    user_id: str,
    current_user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """Delete all saved chat messages/threads and tickets belonging to `user_id`."""
    clean_user_id = user_id.strip()
    if not clean_user_id:
        raise HTTPException(status_code=400, detail="user_id cannot be empty.")
    if current_user["role"] not in ("agent", "admin") and current_user["user_id"] != clean_user_id:
        raise HTTPException(status_code=403, detail="Cannot delete another user's data.")

    deleted_thread_ids = await delete_user_threads(clean_user_id)
    for tid in deleted_thread_ids:
        await checkpointer.adelete_thread(tid)

    before_count = len(TICKETS)
    TICKETS[:] = [t for t in TICKETS if t.get("user_id") != clean_user_id]
    deleted_tickets = before_count - len(TICKETS)

    if db.db is not None:
        try:
            res = await db.db["tickets"].delete_many({"user_id": clean_user_id})
            deleted_tickets = max(deleted_tickets, res.deleted_count)
        except PyMongoError:
            pass

    return {
        "user_id": clean_user_id,
        "deleted_threads": len(deleted_thread_ids),
        "deleted_tickets": deleted_tickets,
    }


@router.get("/eval")
async def eval_rag(
    k: int = 5,
    include_generation: bool = False,
    _staff: dict = Depends(require_human_agent),
) -> dict[str, Any]:
    """Run RAG retrieval metrics (hybrid vs dense vs sparse) and optional generation eval."""
    if k < 1 or k > 20:
        raise HTTPException(status_code=400, detail="k must be between 1 and 20.")

    retrieval = {
        mode: evaluate_retrieval(k=k, mode=mode)
        for mode in ("hybrid", "dense", "sparse")
    }
    report: dict[str, Any] = {
        "summary": {
            mode: {
                "hit_rate": res["hit_rate"],
                f"recall@{k}": res["recall_at_k"],
                f"precision@{k}": res["precision_at_k"],
                "mrr": res["mrr"],
            }
            for mode, res in retrieval.items()
        },
        "hybrid_details": retrieval["hybrid"]["details"],
    }
    if include_generation:
        try:
            report["generation"] = await evaluate_generation()
        except Exception:
            logger.exception("Generation evaluation failed")
            report["generation_error"] = "Generation evaluation failed."
    return report

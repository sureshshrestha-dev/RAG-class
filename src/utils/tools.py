import asyncio
from datetime import datetime, timezone
import re
from typing import Annotated, Literal
import uuid

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.graph import END
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from llama_index.core.tools import FunctionTool
import sympy as sp

from src.core.db import db
from src.core.qdrant import qdrant
from src.utils.guardrails import mask_pii
from src.utils.llm import get_embeddings
from src.utils.sample_data import KNOWLEDGE_COLLECTION, seed_knowledge

TICKETS: list[dict] = []
UNANSWERED_QUERIES: list[dict] = []


async def _safe_insert(collection_name: str, record: dict) -> None:
    try:
        await db.db[collection_name].insert_one(dict(record))
    except Exception:
        pass


def _persist_record(collection_name: str, record: dict) -> None:
    """Save a copy to MongoDB asynchronously when connected; always keeps in-memory list updated."""
    if db.db is None:
        return
    try:
        loop = asyncio.get_running_loop()
        loop.create_task(_safe_insert(collection_name, record))
    except RuntimeError:
        pass


def _clean_contact_number(contact_number: str) -> str | None:
    digits = re.sub(r"\D", "", contact_number or "")
    if len(digits) < 7:
        return None
    return contact_number.strip()


def _create_ticket(
    ticket_type: str,
    contact_number: str,
    issue_description: str,
    reference_key: str,
    reference_value: str,
    user_id: str | None = None,
    thread_id: str | None = None,
) -> str:
    clean_contact = _clean_contact_number(contact_number)
    if not clean_contact:
        return (
            "Error: A valid user contact number is required before creating a ticket. "
            "Ask the user for their phone/contact number first."
        )
    if not issue_description or not issue_description.strip():
        return "Error: issue_description cannot be empty."

    ticket = {
        "ticket_id": f"TKT-{uuid.uuid4().hex[:8].upper()}",
        "user_id": user_id,
        "thread_id": thread_id,
        "ticket_type": ticket_type,
        "contact_number": clean_contact,
        "issue_description": issue_description.strip(),
        reference_key: reference_value.strip(),
        "status": "open",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    TICKETS.append(ticket)
    _persist_record("tickets", ticket)
    return (
        f"Ticket {ticket['ticket_id']} created ({ticket_type}). "
        f"Our human team will contact {clean_contact} shortly."
    )


# --------------------------------------------------------------------------
# Search Agent Tools
# --------------------------------------------------------------------------
DocType = Literal["about", "policy", "product", "faq", "general"]


@tool
def search_knowledge(
    query: str,
    doc_type: DocType | None = None,
    source: str | None = None,
    keyword: str | None = None,
) -> str:
    """Search the Qdrant knowledge base (company info, policies, products, FAQs, PDFs) using hybrid search.

    Args:
        query: Natural language search query.
        doc_type: Optional document type filter: about, policy, product, faq, or general.
        source: Optional exact source filename filter (e.g. 'policies.md', 'handbook.pdf').
        keyword: Optional exact keyword or model code that must appear in the text.
    """
    seed_knowledge(force=False)

    filters = {}
    if doc_type:
        filters["doc_type"] = doc_type.strip().lower()
    if source:
        filters["source"] = source.strip()

    query_vector = get_embeddings().embed_query(query)
    results = qdrant.hybrid_search(
        collection_name=KNOWLEDGE_COLLECTION,
        query_text=query,
        query_vector=query_vector,
        limit=5,
        filters=filters or None,
        keyword=keyword.strip() if keyword else None,
    )

    if not results:
        return "NO_RESULTS_FOUND"

    formatted = []
    for point in results:
        payload = point.payload or {}
        formatted.append(
            f"- [{payload.get('doc_type')}] {payload.get('source')} "
            f"(section={payload.get('section')}, score={point.score:.4f})\n"
            f"  {payload.get('text')}"
        )
    return "\n".join(formatted)


@tool
def information_not_found(
    query: str,
    reason: str,
    state: Annotated[dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Call this tool when Qdrant search does not contain the answer to the user's question.

    This stops the bot from making up fake data and returns a blank reply so a human can take over.
    """
    safe_query, _ = mask_pii(query.strip(), mask_phone=True)
    safe_reason, _ = mask_pii(reason.strip(), mask_phone=True)
    record = {
        "user_id": state.get("user_id"),
        "thread_id": state.get("thread_id"),
        "query": safe_query,
        "reason": safe_reason,
        "status": "pending",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    UNANSWERED_QUERIES.append(record)
    _persist_record("unanswered_queries", record)

    tool_msg = ToolMessage(
        content="Recorded as unanswered for human follow-up.",
        name="information_not_found",
        tool_call_id=tool_call_id,
    )
    return Command(
        goto=END,
        graph=Command.PARENT,
        update={
            "messages": state["messages"] + [tool_msg, AIMessage(content="")],
            "active_agent": "search_agent",
            "needs_human": True,
        },
    )


# --------------------------------------------------------------------------
# Ticket Agent Tools
# --------------------------------------------------------------------------
@tool
def create_booking_ticket(
    contact_number: str,
    issue_description: str,
    state: Annotated[dict, InjectedState],
    product_name: str = "",
) -> str:
    """Create a booking ticket so a human agent can contact the user to finalize a booking.

    Args:
        contact_number: User's phone or contact number collected from the conversation.
        issue_description: Clear summary of what the user wants to book and any details.
        product_name: Name of the product being booked, if known.
    """
    return _create_ticket(
        ticket_type="booking",
        contact_number=contact_number,
        issue_description=issue_description,
        reference_key="product_name",
        reference_value=product_name,
        user_id=state.get("user_id"),
        thread_id=state.get("thread_id"),
    )


@tool
def create_refund_ticket(
    contact_number: str,
    issue_description: str,
    state: Annotated[dict, InjectedState],
    order_id: str = "",
) -> str:
    """Create a cancellation or refund ticket so a human agent can assist the user.

    Args:
        contact_number: User's phone or contact number collected from the conversation.
        issue_description: Clear summary of the cancellation or refund request.
        order_id: Order ID if the user provided one.
    """
    return _create_ticket(
        ticket_type="cancellation_refund",
        contact_number=contact_number,
        issue_description=issue_description,
        reference_key="order_id",
        reference_value=order_id,
        user_id=state.get("user_id"),
        thread_id=state.get("thread_id"),
    )


# --------------------------------------------------------------------------
# Existing math tools (kept for src/routers/agent.py compatibility)
# --------------------------------------------------------------------------
def simplify_math(expression: str) -> str:
    """Simplify or evaluate a math expression."""
    if not expression or not expression.strip():
        return "Error: expression cannot be empty."
    try:
        return str(sp.simplify(sp.sympify(expression)))
    except Exception as exc:
        return f"Error simplifying '{expression}': {exc}"


def AddTool(first_digit: int | float, second_digit: int | float) -> int | float:
    """Add two numbers together."""
    return first_digit + second_digit


def MulTool(first_digit: int | float, second_digit: int | float) -> int | float:
    """Multiply two numbers."""
    return first_digit * second_digit


math_tools = [
    FunctionTool.from_defaults(fn=simplify_math),
    FunctionTool.from_defaults(fn=AddTool),
    FunctionTool.from_defaults(fn=MulTool),
]

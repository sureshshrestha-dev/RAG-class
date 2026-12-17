from datetime import datetime, timezone
import uuid

from pymongo.errors import PyMongoError

from src.core.db import db
from src.utils.guardrails import mask_pii

CHAT_THREADS: dict[str, dict] = {}
COLLECTION_NAME = "chat_threads"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


async def get_thread(thread_id: str) -> dict | None:
    """Fetch a conversation thread from MongoDB (if writable/readable) or in-memory store."""
    if db.db is not None:
        try:
            doc = await db.db[COLLECTION_NAME].find_one({"thread_id": thread_id}, {"_id": 0})
            if doc is not None:
                return doc
        except PyMongoError:
            pass
    return CHAT_THREADS.get(thread_id)


async def create_thread(user_id: str | None = None) -> str:
    """Generate a guaranteed-unique thread_id and initialize its thread record."""
    while True:
        thread_id = str(uuid.uuid4())
        if await get_thread(thread_id) is None:
            break

    now = _now_iso()
    doc = {
        "thread_id": thread_id,
        "user_id": user_id,
        "active_agent": "supervisor_agent",
        "needs_human": False,
        "messages": [],
        "created_at": now,
        "updated_at": now,
    }
    CHAT_THREADS[thread_id] = doc

    if db.db is not None:
        try:
            await db.db[COLLECTION_NAME].insert_one(dict(doc))
        except PyMongoError:
            pass
    return thread_id


async def append_turn(
    thread_id: str,
    user_message: str,
    reply: str,
    active_agent: str,
    needs_human: bool,
) -> None:
    """Save the user message and assistant reply to the thread in MongoDB and memory."""
    now = _now_iso()
    safe_user_msg, _ = mask_pii(user_message, mask_phone=True)
    safe_reply, _ = mask_pii(reply, mask_phone=True)
    new_messages = [
        {"role": "user", "content": safe_user_msg, "timestamp": now},
        {"role": "assistant", "content": safe_reply, "agent": active_agent, "timestamp": now},
    ]

    if thread_id in CHAT_THREADS:
        CHAT_THREADS[thread_id]["messages"].extend(new_messages)
        CHAT_THREADS[thread_id]["active_agent"] = active_agent
        CHAT_THREADS[thread_id]["needs_human"] = needs_human
        CHAT_THREADS[thread_id]["updated_at"] = now

    if db.db is not None:
        try:
            await db.db[COLLECTION_NAME].update_one(
                {"thread_id": thread_id},
                {
                    "$push": {"messages": {"$each": new_messages}},
                    "$set": {
                        "active_agent": active_agent,
                        "needs_human": needs_human,
                        "updated_at": now,
                    },
                },
            )
        except PyMongoError:
            pass


async def append_human_reply(thread_id: str, message: str, agent_id: str) -> dict | None:
    """Append a human agent's reply into a thread and clear its needs_human flag."""
    thread = await get_thread(thread_id)
    if thread is None:
        return None

    now = _now_iso()
    safe_reply, _ = mask_pii(message, mask_phone=True)
    entry = {
        "role": "assistant",
        "content": safe_reply,
        "agent": f"human:{agent_id}",
        "timestamp": now,
    }

    if thread_id in CHAT_THREADS:
        CHAT_THREADS[thread_id]["messages"].append(entry)
        CHAT_THREADS[thread_id]["active_agent"] = "supervisor_agent"
        CHAT_THREADS[thread_id]["needs_human"] = False
        CHAT_THREADS[thread_id]["updated_at"] = now

    if db.db is not None:
        try:
            await db.db[COLLECTION_NAME].update_one(
                {"thread_id": thread_id},
                {
                    "$push": {"messages": entry},
                    "$set": {
                        "active_agent": "supervisor_agent",
                        "needs_human": False,
                        "updated_at": now,
                    },
                },
            )
        except PyMongoError:
            pass

    return await get_thread(thread_id)


async def get_user_past_messages(
    user_id: str,
    exclude_thread_id: str | None = None,
    limit_threads: int = 5,
    max_messages: int = 12,
) -> list[dict[str, str]]:
    """Fetch recent past messages across previous threads for `user_id` in chronological order."""
    docs: list[dict] = []
    if db.db is not None:
        try:
            query: dict = {"user_id": user_id}
            if exclude_thread_id:
                query["thread_id"] = {"$ne": exclude_thread_id}
            docs = (
                await db.db[COLLECTION_NAME]
                .find(query, {"_id": 0, "messages": 1, "updated_at": 1})
                .sort("updated_at", -1)
                .to_list(length=limit_threads)
            )
            docs.reverse()
        except PyMongoError:
            docs = []

    if not docs:
        matching = [
            doc
            for doc in CHAT_THREADS.values()
            if doc.get("user_id") == user_id and doc.get("thread_id") != exclude_thread_id
        ]
        matching.sort(key=lambda d: d.get("updated_at", ""))
        docs = matching[-limit_threads:]

    history: list[dict[str, str]] = []
    for doc in docs:
        for msg in doc.get("messages", []):
            content = msg.get("content")
            if content:
                history.append({"role": msg["role"], "content": content})

    return history[-max_messages:]


async def delete_user_threads(user_id: str) -> list[str]:
    """Delete all saved threads and messages for `user_id` and return deleted thread IDs."""
    thread_ids = {
        tid for tid, doc in CHAT_THREADS.items() if doc.get("user_id") == user_id
    }

    if db.db is not None:
        try:
            docs = await db.db[COLLECTION_NAME].find(
                {"user_id": user_id}, {"_id": 0, "thread_id": 1}
            ).to_list(length=500)
            thread_ids.update(d["thread_id"] for d in docs if d.get("thread_id"))
            await db.db[COLLECTION_NAME].delete_many({"user_id": user_id})
        except PyMongoError:
            pass

    for tid in thread_ids:
        CHAT_THREADS.pop(tid, None)

    return sorted(thread_ids)

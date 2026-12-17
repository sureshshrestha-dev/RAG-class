import asyncio
import json
import os
from typing import Any

from dotenv import load_dotenv
from google import genai
from openai import AsyncOpenAI
from ragas.embeddings import GoogleEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from src.core.db import db
from src.core.qdrant import qdrant
from src.utils.chat_store import CHAT_THREADS, COLLECTION_NAME
from src.utils.llm import get_embeddings, get_llm
from src.utils.sample_data import KNOWLEDGE_COLLECTION, seed_knowledge

load_dotenv()

RAGAS_CASES: list[dict[str, str]] = [
    {
        "query": "Where is the Kathmandu showroom and what are its opening hours?",
        "reference": "The Main Showroom is at Durbar Marg, Kathmandu, open Sunday to Friday from 10:00 AM to 7:30 PM.",
    },
    {
        "query": "What is the return window for Apple devices and how long do refunds take?",
        "reference": "Apple devices have a 14-day return window in unopened or like-new condition, and approved refunds take 5 to 7 business days.",
    },
    {
        "query": "How much does the Sony WH-1000XM5 cost and is it in stock?",
        "reference": "The Sony WH-1000XM5 Wireless Headphones cost $349 and are currently in stock.",
    },
    {
        "query": "What discount do university students get?",
        "reference": "Verified university students receive a 5% discount on laptops and monitors.",
    },
    {
        "query": "Which digital wallets and payment methods are accepted?",
        "reference": "Accepted payment methods are eSewa, Khalti, Visa/Mastercard, bank transfer, and Cash on Delivery for orders under $500 within Kathmandu Valley.",
    },
]


def _get_ragas_judges():
    """Configure Groq LLM and Gemini embeddings for RAGAS 0.4+ metrics."""
    groq_key = os.getenv("GROQ_API_KEY")
    google_key = os.getenv("GOOGLE_API_KEY")
    if not groq_key or not google_key:
        raise ValueError("GROQ_API_KEY and GOOGLE_API_KEY must be set.")

    groq_client = AsyncOpenAI(
        api_key=groq_key,
        base_url="https://api.groq.com/openai/v1",
    )
    ragas_llm = llm_factory(
        os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip(),
        client=groq_client,
        max_tokens=4096,
    )
    google_client = genai.Client(api_key=google_key)
    ragas_emb = GoogleEmbeddings(
        client=google_client,
        model=os.getenv("embedding_model", "gemini-embedding-001").strip(),
    )
    return ragas_llm, ragas_emb


def _retrieve_contexts(query: str, k: int = 5) -> list[str]:
    """Fetch top-k chunks from Qdrant hybrid search for a query."""
    query_vec = get_embeddings().embed_query(query)
    points = qdrant.hybrid_search(
        collection_name=KNOWLEDGE_COLLECTION,
        query_text=query,
        query_vector=query_vec,
        limit=k,
    )
    return [(p.payload or {}).get("text", "") for p in points if (p.payload or {}).get("text")]


def _generate_answer(query: str, contexts: list[str]) -> str:
    """Generate a grounded answer from retrieved contexts using Groq."""
    llm = get_llm(temperature=0)
    context_block = "\n\n".join(contexts)
    prompt = (
        "Answer concisely in 1-2 sentences using ONLY the context below.\n\n"
        f"Context:\n{context_block}\n\nQuestion: {query}"
    )
    return str(llm.invoke(prompt).content or "")


async def _load_saved_chat_samples(limit: int = 10, k: int = 5) -> list[dict[str, Any]]:
    """Build RAGAS samples (no ground-truth reference needed) from saved user chats."""
    docs: list[dict] = []
    if db.db is not None:
        try:
            docs = await db.db[COLLECTION_NAME].find({}, {"_id": 0}).sort("updated_at", -1).to_list(length=limit)
        except Exception:
            docs = []
    if not docs:
        docs = list(CHAT_THREADS.values())[-limit:]

    samples: list[dict[str, Any]] = []
    for doc in docs:
        msgs = doc.get("messages", [])
        for i in range(len(msgs) - 1):
            if msgs[i].get("role") == "user" and msgs[i + 1].get("role") == "assistant":
                answer = msgs[i + 1].get("content", "")
                if not answer:
                    continue
                query = msgs[i]["content"]
                samples.append(
                    {
                        "user_input": query,
                        "response": answer,
                        "retrieved_contexts": _retrieve_contexts(query, k=k),
                    }
                )
    return samples[:limit]


async def _score_with_retry(coro_fn, max_retries: int = 4, base_delay: float = 4.0):
    """Retry a RAGAS metric call when hitting Groq TPM rate limits."""
    for attempt in range(max_retries):
        try:
            return (await coro_fn()).value
        except Exception as exc:
            if "429" not in str(exc) and "rate_limit" not in str(exc).lower():
                raise
            if attempt == max_retries - 1:
                raise
            await asyncio.sleep(base_delay * (attempt + 1))


async def evaluate_with_ragas(
    k: int = 3,
    use_saved_chats: bool = False,
) -> dict[str, Any]:
    """Run RAGAS evaluation on benchmark cases (or saved chats) and return average + per-sample scores."""
    seed_knowledge(force=False)
    ragas_llm, ragas_emb = _get_ragas_judges()

    faithfulness = Faithfulness(llm=ragas_llm)
    answer_relevancy = AnswerRelevancy(llm=ragas_llm, embeddings=ragas_emb)
    context_precision = ContextPrecision(llm=ragas_llm)
    context_recall = ContextRecall(llm=ragas_llm)

    if use_saved_chats:
        samples = await _load_saved_chat_samples(k=k)
    else:
        samples = []
        for case in RAGAS_CASES:
            contexts = _retrieve_contexts(case["query"], k=k)
            samples.append(
                {
                    "user_input": case["query"],
                    "retrieved_contexts": contexts,
                    "response": _generate_answer(case["query"], contexts),
                    "reference": case["reference"],
                }
            )

    if not samples:
        return {"total_samples": 0, "summary": {}, "details": []}

    details: list[dict[str, Any]] = []
    for sample in samples:
        f_score = await _score_with_retry(
            lambda s=sample: faithfulness.ascore(
                user_input=s["user_input"],
                response=s["response"],
                retrieved_contexts=s["retrieved_contexts"],
            )
        )
        ar_score = await _score_with_retry(
            lambda s=sample: answer_relevancy.ascore(
                user_input=s["user_input"],
                response=s["response"],
            )
        )

        row: dict[str, Any] = {
            "query": sample["user_input"],
            "faithfulness": round(float(f_score), 4),
            "answer_relevancy": round(float(ar_score), 4),
        }

        if "reference" in sample:
            cp_score = await _score_with_retry(
                lambda s=sample: context_precision.ascore(
                    user_input=s["user_input"],
                    reference=s["reference"],
                    retrieved_contexts=s["retrieved_contexts"],
                )
            )
            cr_score = await _score_with_retry(
                lambda s=sample: context_recall.ascore(
                    user_input=s["user_input"],
                    retrieved_contexts=s["retrieved_contexts"],
                    reference=s["reference"],
                )
            )
            row["context_precision"] = round(float(cp_score), 4)
            row["context_recall"] = round(float(cr_score), 4)

        details.append(row)
        await asyncio.sleep(2.0)

    metric_keys = [key for key in ("faithfulness", "answer_relevancy", "context_precision", "context_recall") if key in details[0]]
    summary = {
        key: round(sum(row[key] for row in details) / len(details), 4)
        for key in metric_keys
    }
    return {
        "framework": "ragas",
        "mode": "saved_chats" if use_saved_chats else "benchmark",
        "k": k,
        "total_samples": len(details),
        "summary": summary,
        "details": details,
    }


if __name__ == "__main__":
    result = asyncio.run(evaluate_with_ragas(k=3, use_saved_chats=False))
    print(json.dumps(result, indent=2))

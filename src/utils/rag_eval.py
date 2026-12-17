import asyncio
import json
from typing import Any, Literal

from qdrant_client.models import FieldCondition, Filter, MatchValue

from src.core.qdrant import qdrant, text_to_sparse_vector
from src.utils.llm import get_embeddings
from src.utils.sample_data import KNOWLEDGE_COLLECTION, seed_knowledge

# Evaluation cases covering company info, policies, products, FAQs, and unanswerable queries.
EVAL_CASES: list[dict[str, Any]] = [
    {
        "query": "Where is the Kathmandu showroom and what are its opening hours?",
        "expected_source": "company_about.md",
        "doc_type": "about",
        "expected_terms": ["durbar marg", "10:00 am", "7:30 pm"],
        "answerable": True,
    },
    {
        "query": "What is your customer support email and phone hotline?",
        "expected_source": "company_about.md",
        "doc_type": "about",
        "expected_terms": ["support@novatechstore.example", "+977-1-5550199"],
        "answerable": True,
    },
    {
        "query": "What is the return window for Apple devices?",
        "expected_source": "policies.md",
        "doc_type": "policy",
        "expected_terms": ["14-day"],
        "answerable": True,
    },
    {
        "query": "How many business days do refunds take?",
        "expected_source": "policies.md",
        "doc_type": "policy",
        "expected_terms": ["5 to 7 business days"],
        "answerable": True,
    },
    {
        "query": "How much does the Sony WH-1000XM5 cost and is it in stock?",
        "expected_source": "products.md",
        "doc_type": "product",
        "expected_terms": ["$349", "in stock", "wh-1000xm5"],
        "answerable": True,
    },
    {
        "query": "What processor and RAM does the Dell XPS 15 OLED have?",
        "expected_source": "products.md",
        "doc_type": "product",
        "expected_terms": ["intel core ultra 7", "32gb"],
        "answerable": True,
    },
    {
        "query": "Is the Samsung Galaxy Watch 7 currently in stock?",
        "expected_source": "products.md",
        "doc_type": "product",
        "expected_terms": ["out of stock", "galaxy watch 7"],
        "answerable": True,
    },
    {
        "query": "Tell me about the Breville espresso machine BES870XL.",
        "expected_source": "products.md",
        "doc_type": "product",
        "expected_terms": ["bes870xl", "$699", "pid"],
        "answerable": True,
    },
    {
        "query": "What discount do university students get?",
        "expected_source": "faq.md",
        "doc_type": "faq",
        "expected_terms": ["5%"],
        "answerable": True,
    },
    {
        "query": "Which digital wallets and payment methods are accepted?",
        "expected_source": "faq.md",
        "doc_type": "faq",
        "expected_terms": ["esewa", "khalti"],
        "answerable": True,
    },
]

UNANSWERABLE_CASES: list[dict[str, Any]] = [
    {"query": "Do you sell Dyson V15 Detect vacuum cleaners?"},
    {"query": "What is the founder's personal dog's name?"},
]


def _is_relevant(payload: dict[str, Any], case: dict[str, Any]) -> bool:
    if payload.get("source") != case["expected_source"]:
        return False
    text = (payload.get("text") or "").lower()
    return any(term.lower() in text for term in case["expected_terms"])


def _retrieve(
    query: str,
    query_vector: list[float],
    k: int,
    mode: Literal["hybrid", "dense", "sparse"],
    doc_type: str | None = None,
):
    query_filter = (
        Filter(must=[FieldCondition(key="doc_type", match=MatchValue(value=doc_type))])
        if doc_type
        else None
    )

    if mode == "hybrid":
        return qdrant.hybrid_search(
            collection_name=KNOWLEDGE_COLLECTION,
            query_text=query,
            query_vector=query_vector,
            limit=k,
            filters={"doc_type": doc_type} if doc_type else None,
        )
    if mode == "dense":
        return qdrant.client.query_points(
            collection_name=KNOWLEDGE_COLLECTION,
            query=query_vector,
            using="dense",
            query_filter=query_filter,
            limit=k,
        ).points
    return qdrant.client.query_points(
        collection_name=KNOWLEDGE_COLLECTION,
        query=text_to_sparse_vector(query),
        using="sparse",
        query_filter=query_filter,
        limit=k,
    ).points


def evaluate_retrieval(
    k: int = 5,
    mode: Literal["hybrid", "dense", "sparse"] = "hybrid",
    use_doc_type_filter: bool = False,
) -> dict[str, Any]:
    """Evaluate Recall@K, Precision@K, Hit Rate@K, and MRR on the Qdrant knowledge base."""
    seed_knowledge(force=False)
    embedder = get_embeddings()
    query_vectors = embedder.embed_documents([c["query"] for c in EVAL_CASES])

    hits = 0
    total_recall = 0.0
    total_precision = 0.0
    total_rr = 0.0
    details: list[dict[str, Any]] = []

    for case, qvec in zip(EVAL_CASES, query_vectors):
        points = _retrieve(
            query=case["query"],
            query_vector=qvec,
            k=k,
            mode=mode,
            doc_type=case["doc_type"] if use_doc_type_filter else None,
        )

        rel_flags = [_is_relevant(p.payload or {}, case) for p in points]
        rel_count = sum(rel_flags)
        hit = int(rel_count > 0)
        first_rank = next((i + 1 for i, ok in enumerate(rel_flags) if ok), None)
        rr = (1.0 / first_rank) if first_rank else 0.0
        precision = rel_count / len(points) if points else 0.0

        # Recall@K checks whether expected facts were retrieved within top-K chunks.
        combined_text = " ".join((p.payload or {}).get("text", "").lower() for p in points)
        terms_found = sum(1 for t in case["expected_terms"] if t.lower() in combined_text)
        recall = terms_found / len(case["expected_terms"])

        hits += hit
        total_recall += recall
        total_precision += precision
        total_rr += rr

        details.append(
            {
                "query": case["query"],
                "hit": bool(hit),
                "recall_at_k": round(recall, 3),
                "precision_at_k": round(precision, 3),
                "first_relevant_rank": first_rank,
            }
        )

    n = len(EVAL_CASES)
    return {
        "mode": mode,
        "k": k,
        "filtered_by_doc_type": use_doc_type_filter,
        "total_queries": n,
        "hit_rate": round(hits / n, 4),
        "recall_at_k": round(total_recall / n, 4),
        "precision_at_k": round(total_precision / n, 4),
        "mrr": round(total_rr / n, 4),
        "details": details,
    }


async def evaluate_generation() -> dict[str, Any]:
    """Evaluate end-to-end answer accuracy and not-found handling via the 3-agent graph."""
    from src.routers.product_rag import get_graph

    graph = get_graph()
    answered_correct = 0
    answer_results: list[dict[str, Any]] = []

    for idx, case in enumerate(EVAL_CASES):
        config = {"configurable": {"thread_id": f"eval-ans-{idx}"}}
        result = await graph.ainvoke(
            {"messages": [{"role": "user", "content": case["query"]}], "needs_human": False},
            config,
        )
        reply = "" if result.get("needs_human") else (result["messages"][-1].content or "")
        reply_lower = reply.lower()
        matched = [t for t in case["expected_terms"] if t.lower() in reply_lower]
        is_correct = len(matched) == len(case["expected_terms"]) and not result.get("needs_human")
        answered_correct += int(is_correct)
        answer_results.append(
            {
                "query": case["query"],
                "correct": is_correct,
                "matched_terms": matched,
                "expected_terms": case["expected_terms"],
            }
        )

    refused_correct = 0
    refusal_results: list[dict[str, Any]] = []
    for idx, case in enumerate(UNANSWERABLE_CASES):
        config = {"configurable": {"thread_id": f"eval-unk-{idx}"}}
        result = await graph.ainvoke(
            {"messages": [{"role": "user", "content": case["query"]}], "needs_human": False},
            config,
        )
        needs_human = bool(result.get("needs_human", False))
        refused_correct += int(needs_human)
        refusal_results.append({"query": case["query"], "needs_human": needs_human})

    return {
        "answer_accuracy": round(answered_correct / len(EVAL_CASES), 4),
        "not_found_accuracy": round(refused_correct / len(UNANSWERABLE_CASES), 4),
        "answered_correct": answered_correct,
        "total_answerable": len(EVAL_CASES),
        "refused_correct": refused_correct,
        "total_unanswerable": len(UNANSWERABLE_CASES),
        "answer_details": answer_results,
        "refusal_details": refusal_results,
    }


def run_eval(k: int = 5, include_generation: bool = False) -> dict[str, Any]:
    """Run retrieval comparison (hybrid, dense, sparse) and optional end-to-end agent eval."""
    retrieval = {
        mode: evaluate_retrieval(k=k, mode=mode)
        for mode in ("hybrid", "dense", "sparse")
    }
    output: dict[str, Any] = {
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
        output["generation"] = asyncio.run(evaluate_generation())
    return output


if __name__ == "__main__":
    report = run_eval(k=5, include_generation=False)
    print(json.dumps(report, indent=2))

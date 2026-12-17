from collections import Counter
import os
import re
import uuid
import zlib

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchText,
    MatchValue,
    Modifier,
    PayloadSchemaType,
    PointStruct,
    Prefetch,
    Range,
    SparseVector,
    SparseVectorParams,
    TextIndexParams,
    TextIndexType,
    TokenizerType,
    VectorParams,
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "have", "in", "is", "it", "of", "on", "or", "that", "the",
    "to", "was", "were", "with",
}


def text_to_sparse_vector(text: str) -> SparseVector:
    """Convert text into a term-frequency sparse vector for Qdrant IDF scoring."""
    tokens = [
        tok for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) > 1 and tok not in STOPWORDS
    ]
    if not tokens:
        return SparseVector(indices=[], values=[])

    counts = Counter(zlib.crc32(tok.encode("utf-8")) % 2_000_003 for tok in tokens)
    indices = sorted(counts.keys())
    values = [float(counts[idx]) for idx in indices]
    return SparseVector(indices=indices, values=values)


class QdrantManager:
    """Simple wrapper around QdrantClient for collection, indexing, and search operations."""

    def __init__(self, url: str | None = None, api_key: str | None = None):
        resolved_url = url or os.getenv("QDRANT_URL", "http://localhost:6333")
        resolved_key = api_key if api_key is not None else os.getenv("QDRANT_API_KEY")
        self.client = QdrantClient(url=resolved_url, api_key=resolved_key or None)

    def create_collection(
        self,
        collection_name: str,
        vector_size: int = 3072,
        distance: Distance = Distance.COSINE,
    ) -> None:
        if self.client.collection_exists(collection_name):
            print(f"Collection '{collection_name}' already exists.")
            return
        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=distance),
        )
        print(f"Created collection '{collection_name}'.")

    def create_hybrid_collection(
        self,
        collection_name: str,
        vector_size: int = 3072,
        distance: Distance = Distance.COSINE,
    ) -> None:
        """Create a collection with named dense + IDF sparse vectors and payload indexes."""
        if not self.client.collection_exists(collection_name):
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config={"dense": VectorParams(size=vector_size, distance=distance)},
                sparse_vectors_config={"sparse": SparseVectorParams(modifier=Modifier.IDF)},
            )
            print(f"Created hybrid collection '{collection_name}'.")

        self.create_knowledge_indexes(collection_name)

    def create_knowledge_indexes(self, collection_name: str) -> None:
        """Create full-text and metadata payload indexes for fast keyword and filtered search."""
        self.client.create_payload_index(
            collection_name=collection_name,
            field_name="text",
            field_schema=TextIndexParams(
                type=TextIndexType.TEXT,
                tokenizer=TokenizerType.WORD,
                lowercase=True,
            ),
        )
        keyword_fields = ["source", "file_type", "doc_type", "section"]
        for field in keyword_fields:
            self.client.create_payload_index(
                collection_name=collection_name,
                field_name=field,
                field_schema=PayloadSchemaType.KEYWORD,
            )
        self.client.create_payload_index(
            collection_name=collection_name,
            field_name="chunk_index",
            field_schema=PayloadSchemaType.INTEGER,
        )

    def delete_collection(self, collection_name: str) -> None:
        if not self.client.collection_exists(collection_name):
            print(f"Collection '{collection_name}' does not exist.")
            return
        self.client.delete_collection(collection_name=collection_name)
        print(f"Deleted collection '{collection_name}'.")

    def add_documents(
        self,
        collection_name: str,
        vectors: list[list[float]],
        texts: list[str],
        metadatas: list[dict] | None = None,
        ids: list[str | int] | None = None,
    ) -> list[str | int]:
        point_ids = ids if ids is not None else [str(uuid.uuid4()) for _ in texts]
        meta_list = metadatas if metadatas is not None else [{} for _ in texts]
        points = [
            PointStruct(
                id=pid,
                vector=vec,
                payload={"text": text, **meta},
            )
            for pid, vec, text, meta in zip(point_ids, vectors, texts, meta_list)
        ]
        self.client.upsert(collection_name=collection_name, points=points)
        return point_ids

    def add_hybrid_documents(
        self,
        collection_name: str,
        dense_vectors: list[list[float]],
        texts: list[str],
        metadatas: list[dict] | None = None,
        ids: list[str | int] | None = None,
    ) -> list[str | int]:
        """Upsert documents with both dense semantic vectors and sparse keyword vectors."""
        point_ids = ids if ids is not None else [str(uuid.uuid4()) for _ in texts]
        meta_list = metadatas if metadatas is not None else [{} for _ in texts]
        points = [
            PointStruct(
                id=pid,
                vector={
                    "dense": dense_vec,
                    "sparse": text_to_sparse_vector(text),
                },
                payload={"text": text, **meta},
            )
            for pid, dense_vec, text, meta in zip(point_ids, dense_vectors, texts, meta_list)
        ]
        self.client.upsert(collection_name=collection_name, points=points)
        return point_ids

    def _build_filter(
        self,
        filters: dict | None = None,
        extra_conditions: list[FieldCondition] | None = None,
        max_price: float | None = None,
    ) -> Filter | None:
        """Build a Qdrant Filter from metadata key-value pairs, price range, and extra conditions."""
        conditions = list(extra_conditions or [])
        if filters:
            conditions.extend(
                FieldCondition(key=key, match=MatchValue(value=value))
                for key, value in filters.items()
                if value is not None
            )
        if max_price is not None:
            conditions.append(FieldCondition(key="price", range=Range(lte=max_price)))
        return Filter(must=conditions) if conditions else None

    def search(
        self,
        collection_name: str,
        query_vector: list[float],
        limit: int = 5,
        filters: dict | None = None,
    ):
        """Semantic search by vector similarity, with optional metadata filters."""
        response = self.client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=self._build_filter(filters=filters),
            limit=limit,
        )
        return response.points

    def keyword_search(
        self,
        collection_name: str,
        keyword: str,
        limit: int = 5,
        filters: dict | None = None,
    ):
        """Keyword search on the 'text' field, with optional metadata filters."""
        keyword_condition = FieldCondition(key="text", match=MatchText(text=keyword))
        records, _ = self.client.scroll(
            collection_name=collection_name,
            scroll_filter=self._build_filter(
                filters=filters,
                extra_conditions=[keyword_condition],
            ),
            limit=limit,
        )
        return records

    def hybrid_search(
        self,
        collection_name: str,
        query_text: str,
        query_vector: list[float],
        limit: int = 5,
        filters: dict | None = None,
        max_price: float | None = None,
        keyword: str | None = None,
    ):
        """Combine dense semantic + sparse keyword search using RRF fusion and metadata filters."""
        extra = [FieldCondition(key="text", match=MatchText(text=keyword))] if keyword else None
        query_filter = self._build_filter(
            filters=filters,
            extra_conditions=extra,
            max_price=max_price,
        )

        sparse_query = text_to_sparse_vector(query_text)
        prefetch = [
            Prefetch(
                query=query_vector,
                using="dense",
                filter=query_filter,
                limit=limit * 2,
            )
        ]
        if sparse_query.indices:
            prefetch.append(
                Prefetch(
                    query=sparse_query,
                    using="sparse",
                    filter=query_filter,
                    limit=limit * 2,
                )
            )

        response = self.client.query_points(
            collection_name=collection_name,
            prefetch=prefetch,
            query=FusionQuery(fusion=Fusion.RRF),
            limit=limit,
        )
        return response.points

    def delete_document(self, collection_name: str, doc_id: str | int) -> None:
        self.client.delete(
            collection_name=collection_name,
            points_selector=[doc_id],
        )


qdrant = QdrantManager()

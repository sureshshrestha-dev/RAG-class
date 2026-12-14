import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchText,
    MatchValue,
    PointStruct,
    VectorParams,
)


class QdrantManager:
    """Simple wrapper around QdrantClient for common collection and document operations."""

    def __init__(self, url: str = "http://localhost:6333"):
        self.client = QdrantClient(url=url)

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

    def _build_filter(
        self,
        filters: dict | None = None,
        extra_conditions: list[FieldCondition] | None = None,
    ) -> Filter | None:
        """Build a Qdrant Filter from metadata key-value pairs and extra conditions."""
        conditions = list(extra_conditions or [])
        if filters:
            conditions.extend(
                FieldCondition(key=key, match=MatchValue(value=value))
                for key, value in filters.items()
            )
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

    def delete_document(self, collection_name: str, doc_id: str | int) -> None:
        self.client.delete(
            collection_name=collection_name,
            points_selector=[doc_id],
        )


qdrant = QdrantManager()

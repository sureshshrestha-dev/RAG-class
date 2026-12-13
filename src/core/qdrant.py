import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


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

    def search(
        self,
        collection_name: str,
        query_vector: list[float],
        limit: int = 5,
    ):
        response = self.client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=limit,
        )
        return response.points

    def delete_document(self, collection_name: str, doc_id: str | int) -> None:
        self.client.delete(
            collection_name=collection_name,
            points_selector=[doc_id],
        )


qdrant = QdrantManager()

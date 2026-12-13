import os
from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from pydantic import BaseModel

from src.core.qdrant import qdrant

load_dotenv()

router = APIRouter(prefix="/qdrant", tags=["qdrant"])


def get_embed_model() -> GoogleGenAIEmbedding:
    return GoogleGenAIEmbedding(
        model_name=os.getenv("embedding_model", "gemini-embedding-001").strip(),
        api_key=os.getenv("GOOGLE_API_KEY"),
    )


class CreateCollectionRequest(BaseModel):
    collection_name: str
    vector_size: int = 3072


class AddDocumentsRequest(BaseModel):
    texts: list[str]
    metadatas: list[dict] | None = None


@router.get("/collections")
def list_collections():
    return {"collections": [c.name for c in qdrant.client.get_collections().collections]}


@router.post("/collections")
def create_collection(body: CreateCollectionRequest):
    qdrant.create_collection(
        collection_name=body.collection_name,
        vector_size=body.vector_size,
    )
    return {"message": f"Collection '{body.collection_name}' ready."}


@router.delete("/collections/{collection_name}")
def delete_collection(collection_name: str):
    qdrant.delete_collection(collection_name=collection_name)
    return {"message": f"Collection '{collection_name}' deleted."}


@router.post("/collections/{collection_name}/documents")
def add_documents(collection_name: str, body: AddDocumentsRequest):
    if not body.texts:
        raise HTTPException(status_code=400, detail="texts cannot be empty.")
    if body.metadatas is not None and len(body.metadatas) != len(body.texts):
        raise HTTPException(status_code=400, detail="metadatas length must match texts length.")

    vectors = get_embed_model().get_text_embedding_batch(body.texts)

    doc_ids = qdrant.add_documents(
        collection_name=collection_name,
        vectors=vectors,
        texts=body.texts,
        metadatas=body.metadatas,
    )
    return {"ids": doc_ids, "count": len(doc_ids)}


@router.delete("/collections/{collection_name}/documents/{doc_id}")
def delete_document(collection_name: str, doc_id: str):
    qdrant.delete_document(collection_name=collection_name, doc_id=doc_id)
    return {"message": f"Document '{doc_id}' deleted from '{collection_name}'."}

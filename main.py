from contextlib import asynccontextmanager
import os

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.core.db import db
from src.routers.agent import router as agent_router
from src.routers.langgraph import router as langgraph_router
from src.routers.minio import router as minio_router
from src.routers.product_rag import router as product_rag_router
from src.routers.qdrant import router as qdrant_router
from src.utils.auth import get_current_user, require_human_agent

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await db.connect(db_name=os.getenv("DB_NAME", "ragclass"))
    yield
    await db.disconnect()


app = FastAPI(lifespan=lifespan)

allowed_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:8000").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)

app.include_router(qdrant_router, dependencies=[Depends(require_human_agent)])
app.include_router(minio_router, dependencies=[Depends(require_human_agent)])
app.include_router(agent_router, dependencies=[Depends(get_current_user)])
app.include_router(langgraph_router, dependencies=[Depends(get_current_user)])
app.include_router(product_rag_router)


@app.get("/")
def read_root():
    return {"message": "Welcome to RAG Class!"}


@app.get("/health", tags=["health"])
async def health_check():
    try:
        await db.client.admin.command("ping")
        return {"status": "DB connection up"}
    except Exception:
        return JSONResponse(
            content={"status": "DB connection down"},
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

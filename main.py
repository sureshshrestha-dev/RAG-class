from contextlib import asynccontextmanager

from fastapi import FastAPI, status
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
import os

from src.core.db import db
from src.routers.agent import router as agent_router
from src.routers.langgraph import router as langgraph_router
from src.routers.minio import router as minio_router
from src.routers.qdrant import router as qdrant_router

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await db.connect(db_name=os.getenv("DB_NAME", "ragclass"))
    yield
    await db.disconnect()


app = FastAPI(lifespan=lifespan)
app.include_router(qdrant_router)
app.include_router(minio_router)
app.include_router(agent_router)
app.include_router(langgraph_router)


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
import os

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq

load_dotenv()


def get_llm(temperature: float = 0) -> ChatGroq:
    """Return a configured Groq chat model."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set.")

    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
    return ChatGroq(
        model=model,
        api_key=api_key,
        temperature=temperature,
        max_retries=2,
    )


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Return a configured Gemini embedding model."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is not set.")

    model = os.getenv("embedding_model", "gemini-embedding-001").strip()
    return GoogleGenerativeAIEmbeddings(
        model=model,
        google_api_key=api_key,
    )

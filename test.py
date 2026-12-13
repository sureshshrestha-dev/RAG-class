from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.groq import Groq
import os
from dotenv import load_dotenv


load_dotenv()

Settings.embed_model = GoogleGenAIEmbedding(
    model_name=os.getenv("embedding_model", "gemini-embedding-001").strip(),
    api_key=os.getenv("GOOGLE_API_KEY"),
)
Settings.llm = Groq(
    model="openai/gpt-oss-20b",
    api_key=os.getenv("GROQ_API_KEY"),
)
documents = [
    Document(
        text="Python is a popular programming language created by Guido van Rossum.",
        metadata={"category": "programming"},
    ),
    Document(
        text="Nepal is a country in South Asia. Mount Everest is on its border with China.",
        metadata={"category": "geography"},
    ),
    Document(
        text="A vector database stores text as numbers (embeddings) so we can search by meaning.",
        metadata={"category": "ai"},
    ),
]

splitter = SentenceSplitter(chunk_size=512, chunk_overlap=10)
nodes = splitter.get_nodes_from_documents(documents)

print("=== BEFORE EMBEDDING ===")
for i, node in enumerate(nodes, 1):
    print(f"Chunk {i}: {node.text}")
    print(f"  Embedding: {node.embedding}\n")

index = VectorStoreIndex(nodes)

print("=== AFTER EMBEDDING ===")
embedding_dict = index.vector_store.data.embedding_dict
for i, node in enumerate(nodes, 1):
    embedding = embedding_dict.get(node.node_id, [])
    print(f"Chunk {i}: {node.text}")
    print(f"  Embedding dimensions: {len(embedding)}")
    print(f"  First 5 values: {embedding[:5]}\n")

query_engine = index.as_query_engine()

response = query_engine.query("Who created Python?")
print(response)

response = query_engine.query("Where is Mount Everest?")
print(response)
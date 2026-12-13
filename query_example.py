import os
from dotenv import load_dotenv
from llama_index.core import Document, Settings, VectorStoreIndex, get_response_synthesizer
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.groq import Groq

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
        text="Python is a popular programming language created by Guido van Rossum in 1991.",
        metadata={"category": "programming"},
    ),
    Document(
        text="FastAPI is a modern Python web framework used to build fast APIs.",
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

index = VectorStoreIndex.from_documents(documents)
query = "Who created Python and what is it used for?"

# Stage 1: Retrieval (find top-k most relevant chunks)
retriever = VectorIndexRetriever(
    index=index,
    similarity_top_k=3,
)
retrieved_nodes = retriever.retrieve(query)

print("=== 1. RETRIEVAL (top_k=3) ===")
for i, node in enumerate(retrieved_nodes, 1):
    print(f"Node {i} (score={node.score:.4f}): {node.text}")

# Stage 2: Postprocessing (filter/rerank retrieved nodes)
similarity_filter = SimilarityPostprocessor(similarity_cutoff=0.60)
filtered_nodes = similarity_filter.postprocess_nodes(retrieved_nodes)

print("\n=== 2. POSTPROCESSING (similarity_cutoff=0.60) ===")
for i, node in enumerate(filtered_nodes, 1):
    print(f"Kept Node {i} (score={node.score:.4f}): {node.text}")

# Stage 3: Response Synthesis (combine query + filtered nodes -> LLM)
response_synthesizer = get_response_synthesizer(response_mode="compact")

query_engine = RetrieverQueryEngine(
    retriever=retriever,
    response_synthesizer=response_synthesizer,
    node_postprocessors=[similarity_filter],
)

response = query_engine.query(query)
print("\n=== 3. RESPONSE SYNTHESIS (compact) ===")
print(response)

# Bonus: "no_text" mode (runs retrieval + postprocessing without calling the LLM)
no_text_engine = RetrieverQueryEngine.from_args(
    retriever=retriever,
    node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=0.70)],
    response_mode="no_text",
)
no_text_response = no_text_engine.query(query)
print("\n=== BONUS: response_mode='no_text' (similarity_cutoff=0.70) ===")
for node in no_text_response.source_nodes:
    print(f"Source node (score={node.score:.4f}): {node.text}")

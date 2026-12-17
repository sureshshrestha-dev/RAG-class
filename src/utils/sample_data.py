from pathlib import Path
import re
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter
import pymupdf

from src.core.qdrant import qdrant
from src.utils.guardrails import MAX_UPLOAD_BYTES, check_document_guardrails
from src.utils.llm import get_embeddings

KNOWLEDGE_COLLECTION = "knowledge_base"
KNOWLEDGE_DIR = Path(__file__).resolve().parents[1] / "knowledge"
SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}

_splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)


def infer_doc_type(filename: str) -> str:
    """Infer a general document category from the filename."""
    lower = filename.lower()
    if any(k in lower for k in ("about", "company", "overview", "team")):
        return "about"
    if any(k in lower for k in ("policy", "policies", "return", "warranty", "terms", "privacy")):
        return "policy"
    if any(k in lower for k in ("product", "catalog", "item", "price")):
        return "product"
    if any(k in lower for k in ("faq", "help", "support", "guide")):
        return "faq"
    return "general"


def _split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown into (section_title, section_text) pairs while keeping headings."""
    sections: list[tuple[str, list[str]]] = []
    current_title = "general"
    current_lines: list[str] = []

    for line in text.splitlines():
        heading = re.match(r"^(#{1,3})\s+(.+)$", line.strip())
        if heading:
            if current_lines and "\n".join(current_lines).strip():
                sections.append((current_title, "\n".join(current_lines).strip()))
            current_title = heading.group(2).strip()
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines and "\n".join(current_lines).strip():
        sections.append((current_title, "\n".join(current_lines).strip()))
    return sections


def chunk_text(
    text: str,
    source: str,
    file_type: str,
    doc_type: str,
) -> list[dict]:
    """Chunk plain text or Markdown into indexed records with metadata."""
    records: list[dict] = []
    if file_type == "md":
        sections = _split_markdown_sections(text)
    else:
        sections = [("main", text.strip())]

    idx = 0
    for section_title, section_body in sections:
        if not section_body:
            continue
        for piece in _splitter.split_text(section_body):
            records.append(
                {
                    "text": piece,
                    "source": source,
                    "file_type": file_type,
                    "doc_type": doc_type.strip().lower(),
                    "section": section_title,
                    "chunk_index": idx,
                }
            )
            idx += 1
    return records


def chunk_pdf_bytes(
    data: bytes,
    source: str,
    doc_type: str,
) -> list[dict]:
    """Extract text page-by-page from PDF bytes and chunk with page metadata."""
    records: list[dict] = []
    idx = 0
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        for page_num, page in enumerate(pdf, start=1):
            page_text = page.get_text("text").strip()
            if not page_text:
                continue
            for piece in _splitter.split_text(page_text):
                records.append(
                    {
                        "text": piece,
                        "source": source,
                        "file_type": "pdf",
                        "doc_type": doc_type.strip().lower(),
                        "section": f"page_{page_num}",
                        "chunk_index": idx,
                    }
                )
                idx += 1
    return records


def _upsert_chunks(chunks: list[dict], force_recreate: bool = False) -> dict:
    """Embed and upsert document chunks into the Qdrant hybrid collection."""
    if not chunks:
        return {"collection": KNOWLEDGE_COLLECTION, "seeded": False, "count": 0}

    if force_recreate and qdrant.client.collection_exists(KNOWLEDGE_COLLECTION):
        qdrant.delete_collection(KNOWLEDGE_COLLECTION)

    texts = [c["text"] for c in chunks]
    dense_vectors = get_embeddings().embed_documents(texts)
    qdrant.create_hybrid_collection(KNOWLEDGE_COLLECTION, vector_size=len(dense_vectors[0]))

    metadatas = [{k: v for k, v in c.items() if k != "text"} for c in chunks]
    ids = [
        str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{c['source']}:{c['chunk_index']}"))
        for c in chunks
    ]
    qdrant.add_hybrid_documents(
        collection_name=KNOWLEDGE_COLLECTION,
        dense_vectors=dense_vectors,
        texts=texts,
        metadatas=metadatas,
        ids=ids,
    )
    return {"collection": KNOWLEDGE_COLLECTION, "seeded": True, "count": len(chunks)}


def seed_knowledge(force: bool = False) -> dict:
    """Load all .md, .txt, and .pdf files from src/knowledge/ into Qdrant."""
    if not force and qdrant.client.collection_exists(KNOWLEDGE_COLLECTION):
        info = qdrant.client.get_collection(KNOWLEDGE_COLLECTION)
        if (info.points_count or 0) > 0:
            qdrant.create_knowledge_indexes(KNOWLEDGE_COLLECTION)
            return {"collection": KNOWLEDGE_COLLECTION, "seeded": False, "count": info.points_count}

    if not KNOWLEDGE_DIR.exists():
        return {"collection": KNOWLEDGE_COLLECTION, "seeded": False, "count": 0}

    all_chunks: list[dict] = []
    for path in sorted(KNOWLEDGE_DIR.iterdir()):
        ext = path.suffix.lower()
        if not path.is_file() or ext not in SUPPORTED_EXTENSIONS:
            continue
        doc_type = infer_doc_type(path.name)
        if ext == ".pdf":
            all_chunks.extend(chunk_pdf_bytes(path.read_bytes(), source=path.name, doc_type=doc_type))
        else:
            all_chunks.extend(
                chunk_text(
                    path.read_text(encoding="utf-8"),
                    source=path.name,
                    file_type=ext.lstrip("."),
                    doc_type=doc_type,
                )
            )

    return _upsert_chunks(all_chunks, force_recreate=force)


def ingest_raw_text(title: str, content: str, doc_type: str = "general", is_markdown: bool = True) -> dict:
    """Ingest any plain text or Markdown string into the knowledge base."""
    ok, err = check_document_guardrails(content)
    if not ok:
        raise ValueError(err)

    safe_title = Path(title.strip()).name or "untitled.txt"
    file_type = "md" if is_markdown else "txt"
    chunks = chunk_text(content, source=safe_title, file_type=file_type, doc_type=doc_type)
    return _upsert_chunks(chunks, force_recreate=False)


def ingest_file_bytes(filename: str, data: bytes, doc_type: str | None = None) -> dict:
    """Ingest an uploaded .md, .txt, or .pdf file into the knowledge base."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"File too large. Max size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")

    safe_name = Path(filename).name
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Allowed: .md, .txt, .pdf")

    resolved_type = (doc_type or infer_doc_type(safe_name)).strip().lower()
    if ext == ".pdf":
        chunks = chunk_pdf_bytes(data, source=safe_name, doc_type=resolved_type)
    else:
        try:
            decoded = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Text/Markdown files must be valid UTF-8.") from exc
        chunks = chunk_text(
            decoded,
            source=safe_name,
            file_type=ext.lstrip("."),
            doc_type=resolved_type,
        )

    combined = "\n".join(c["text"] for c in chunks)
    ok, err = check_document_guardrails(combined)
    if not ok:
        raise ValueError(err)

    return _upsert_chunks(chunks, force_recreate=False)

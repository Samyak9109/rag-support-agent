import os
import uuid
from pypdf import PdfReader
from docx import Document as DocxDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import re

# Load the embedding model once at application startup.
# This avoids repeatedly loading the model from disk for every request.
embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Initialize a shared Qdrant client instance.
# Reusing a single client improves efficiency across multiple requests.
qdrant_client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))

# Store chunks from all uploaded documents in a single collection.
# Document-level filtering is handled using the document_id stored in each payload.
COLLECTION_NAME = "support_docs"


def ensure_collection():
    """Ensure that the required Qdrant collection exists before storing vectors."""
    if not qdrant_client.collection_exists(COLLECTION_NAME):
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            # The all-MiniLM-L6-v2 model produces 384-dimensional embeddings.
            # Cosine similarity is commonly used for semantic text search.
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        )


def extract_text(file_path: str, filename: str) -> str:
    """Reads raw text out of a pdf/docx/txt file based on its extension."""
    if filename.endswith(".pdf"):
        reader = PdfReader(file_path)
        raw_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif filename.endswith(".docx"):
        doc = DocxDocument(file_path)
        raw_text = "\n".join(p.text for p in doc.paragraphs)
    elif filename.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8") as f:
            raw_text = f.read()
    else:
        raise ValueError(f"Unsupported file type: {filename}")

    return _clean_text(raw_text)

def _clean_text(text: str) -> str:
    """
    Normalizes extracted text before chunking. PDF extraction (especially
    from justified/column layouts) often produces irregular multi-space
    runs between words, which degrades both chunk readability and LLM
    comprehension of the resulting context.
    """
    # collapse runs of 2+ spaces/tabs into a single space
    text = re.sub(r"[ \t]{2,}", " ", text)
    # collapse 3+ consecutive newlines into just 2 (paragraph break)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str) -> list[str]:
    """Split long text into overlapping chunks suitable for embedding."""
    # A small overlap preserves context across chunk boundaries,
    # reducing the chance of losing important information between chunks.
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
    return splitter.split_text(text)


def embed_and_store(chunks: list[str], document_id: int) -> list[str]:
    """
    Generate embeddings for text chunks and store them in Qdrant.

    Returns the generated Qdrant point IDs so they can be persisted in Postgres
    and linked back to the corresponding document chunks.
    """
    ensure_collection()

    # Generate one embedding vector for each text chunk.
    vectors = embedding_model.encode(chunks)

    # Generate a unique Qdrant point ID for each chunk.
    # UUIDs prevent collisions across multiple documents and uploads.
    point_ids = [str(uuid.uuid4()) for _ in chunks]

    # Convert each chunk into Qdrant's point format,
    # including both the vector and the metadata needed for retrieval.
    points = [
        PointStruct(
            id=point_ids[i],
            vector=vectors[i].tolist(),  # Convert NumPy arrays into plain Python lists for Qdrant.
            payload={
                "text": chunks[i],            # Original chunk text used later for LLM context.
                "document_id": document_id,   # Reference to the related Document record in Postgres.
                "chunk_index": i,             # Position of the chunk within the source document.
            },
        )
        for i in range(len(chunks))
    ]

    # Upsert inserts new points or updates existing points with the same IDs.
    qdrant_client.upsert(collection_name=COLLECTION_NAME, points=points)

    return point_ids
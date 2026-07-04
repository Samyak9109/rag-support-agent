import os
from fastapi import FastAPI, UploadFile, File, Depends, HTTPException
from sqlalchemy.orm import Session
from app.db import get_db, engine, Base
from app import models
from app import ingestion
from pydantic import BaseModel
from app import retrieval

# create tables on startup if missing 
Base.metadata.create_all(bind=engine)

app = FastAPI(title="RAG Support Agent")

UPLOAD_DIR = "uploads"
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_FILE_SIZE_MB = 10

class ChatRequest(BaseModel):
    query: str

@app.post("/upload")
async def upload_document(file: UploadFile = File(...), db: Session = Depends(get_db)):
    # --- validate file type by extension ---
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    # read bytes into memory so we can check size before saving to disk
    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(status_code=400, detail=f"File too large: {size_mb:.1f}MB (max {MAX_FILE_SIZE_MB}MB)")

    # --- create postgres row first so we get a document_id to tag chunks/vectors with ---
    doc = models.Document(filename=file.filename, status="processing")
    db.add(doc)
    db.commit()
    db.refresh(doc)  # pulls the auto-generated id back into `doc`

    # --- save file locally, prefixed with doc id to avoid filename collisions ---
    saved_path = os.path.join(UPLOAD_DIR, f"{doc.id}_{file.filename}")
    with open(saved_path, "wb") as f:
        f.write(contents)

    try:
        # --- run ingestion pipeline (reuses your tested functions) ---
        text = ingestion.extract_text(saved_path, file.filename)
        chunks = ingestion.chunk_text(text)
        point_ids = ingestion.embed_and_store(chunks, doc.id)

        # save one Chunk row per chunk, linking to its qdrant vector via point_id
        for i, chunk_val in enumerate(chunks):
            db.add(models.Chunk(
                document_id=doc.id,
                chunk_index=i,
                text_preview=chunk_val[:200],  # short preview only, for admin debug view
                qdrant_point_id=point_ids[i],
            ))

        doc.status = "ready"
        doc.chunk_count = len(chunks)
        db.commit()

    except Exception as e:
        # don't leave doc stuck at "processing" if something breaks mid-pipeline
        doc.status = "failed"
        db.commit()
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

    return {
        "document_id": doc.id,
        "filename": doc.filename,
        "status": doc.status,
        "chunk_count": doc.chunk_count,
    }

@app.post("/chat")
def chat(request: ChatRequest, db: Session = Depends(get_db)):
    """
    Answers a user query against the ingested document set.

    Pipeline: retrieve top-k chunks -> generate grounded answer ->
    persist both sides of the exchange for chat history and future
    evaluation/analytics.
    """
    results = retrieval.search_chunks(request.query)
    answer, confidence = retrieval.generate_answer(request.query, results)

    db.add(models.ChatMessage(role="user", content=request.query))
    db.add(models.ChatMessage(
        role="assistant",
        content=answer,
        confidence=confidence,
        model_used="mistral-small-latest",
    ))
    db.commit()

    return {
        "answer": answer,
        "confidence": confidence,
        "sources": [
            {
                "document_id": point.payload["document_id"],
                "text": point.payload["text"][:150],
                "score": round(score, 3),
            }
            for point, score in results
        ] if results else [],
    }
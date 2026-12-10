"""ResearchIQ API: upload files and run chunking + embedding in the background."""

import hashlib
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import psycopg
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app import chat, config, database, gemini_service
from app.file_validation import FileValidationError, validate_upload
from app.file_storage import remove_paper_files
from app.ingestion import ingest_file

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# Set at startup; upload endpoints refuse requests when the database is unavailable
database_ready = False


class ChatRequest(BaseModel):
    chat_id: str = Field(min_length=1, max_length=128)
    question: str = Field(min_length=1, max_length=4000)
    paper_ids: list[str] = Field(min_length=1)
    mode: Literal["question", "comparison", "synthesis"] = "question"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global database_ready
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    try:
        database.init_schema()
        database.mark_interrupted_papers_failed()
        database_ready = True
    except database.DatabaseConfigError as error:
        logger.error("%s; upload endpoints are disabled", error)
    except Exception:
        logger.exception("Database setup failed; check DATABASE_URL in backend/.env")
    if not config.GEMINI_API_KEY:
        logger.warning("GEMINI_API_KEY is not set; ingestion will fail until it is added to backend/.env")
    yield


app = FastAPI(title="ResearchIQ API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


def _require_database() -> None:
    if not database_ready:
        raise HTTPException(status_code=503, detail="Database is not available. Check the server configuration.")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "database": "ready" if database_ready else "unavailable",
        "gemini_key_configured": bool(config.GEMINI_API_KEY),
    }


@app.post("/papers")
def upload_papers(background_tasks: BackgroundTasks, files: list[UploadFile] = File(...)):
    """Accept several files at once. Each one is validated separately and, if valid,
    queued for chunking + embedding. Returns a result per file.
    (A plain `def` endpoint runs in a worker thread, so blocking DB calls are fine here.)"""
    _require_database()
    if len(files) > config.MAX_FILES_PER_UPLOAD:
        raise HTTPException(status_code=400, detail=f"At most {config.MAX_FILES_PER_UPLOAD} files per upload.")

    # Read one byte past the limit so oversized files are detected without loading them fully
    read_limit = config.MAX_FILE_SIZE_MB * 1024 * 1024 + 1
    results = []
    for upload in files:
        filename = (upload.filename or "unnamed")[:255]
        content = upload.file.read(read_limit)
        results.append(_accept_file(filename, content, background_tasks))
    return {"results": results}


def _accept_file(filename: str, content: bytes, background_tasks: BackgroundTasks) -> dict:
    """Validate, de-duplicate, store and queue one file."""
    try:
        file_type = validate_upload(filename, content)
    except FileValidationError as error:
        return {"filename": filename, "status": "rejected", "message": str(error)}

    file_hash = hashlib.sha256(content).hexdigest()
    existing = database.find_paper_by_hash(file_hash)
    if existing:
        # A file that failed before is retried; anything else is a duplicate
        if existing["status"] == "failed":
            database.update_paper_status(existing["id"], "queued")
            background_tasks.add_task(ingest_file, existing["id"], existing["stored_path"], existing["file_type"])
            return {"filename": filename, "status": "queued", "paper_id": existing["id"],
                    "message": "Previously failed; retrying."}
        return {"filename": filename, "status": "duplicate", "paper_id": existing["id"],
                "message": "This file was already uploaded."}

    # Stored under a random name so user-supplied filenames never touch the file system
    paper_id = str(uuid.uuid4())
    stored_path = config.UPLOAD_DIR / f"{paper_id}{Path(filename).suffix.lower()}"
    stored_path.write_bytes(content)

    try:
        database.create_paper(paper_id, filename, file_type, file_hash, str(stored_path))
    except psycopg.errors.UniqueViolation:
        # Same file appeared twice in one upload
        stored_path.unlink(missing_ok=True)
        return {"filename": filename, "status": "duplicate", "message": "This file was already uploaded."}

    background_tasks.add_task(ingest_file, paper_id, str(stored_path), file_type)
    return {"filename": filename, "status": "queued", "paper_id": paper_id}


@app.get("/papers")
def get_papers():
    """List uploaded papers with their processing status."""
    _require_database()
    return {"papers": database.list_papers()}


@app.delete("/papers/pending")
def clear_pending_papers():
    """Remove every queued/processing paper, its chunks, and its stored files."""
    _require_database()
    try:
        pending = database.clear_pending_papers()
    except psycopg.Error as error:
        logger.exception("Could not clear pending papers")
        raise HTTPException(status_code=503, detail="Could not clear pending papers from Supabase.") from error

    cleanup_failures = 0
    for paper in pending:
        cleanup_failures += len(remove_paper_files(paper["id"], paper["stored_path"]))

    return {
        "cleared_count": len(pending),
        "processing_count": sum(paper["status"] == "processing" for paper in pending),
        "cleanup_failures": cleanup_failures,
    }


@app.post("/chat")
def ask_question(request: ChatRequest):
    """Run retrieval-augmented question answering and persist the chat summary."""
    _require_database()
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    paper_ids = sorted(set(request.paper_ids))
    if request.mode == "comparison" and len(paper_ids) < 2:
        raise HTTPException(status_code=400, detail="Select at least two papers to compare.")
    try:
        ready_paper_ids = set(database.get_ready_paper_ids(paper_ids))
    except psycopg.Error as error:
        logger.exception("Could not check chat paper readiness")
        raise HTTPException(status_code=503, detail="Could not read paper status from Supabase.") from error
    if ready_paper_ids != set(paper_ids):
        raise HTTPException(status_code=400, detail="Select papers that have finished processing.")

    try:
        result = chat.chat_graph.invoke({
            "chat_id": request.chat_id,
            "question": question,
            "paper_ids": paper_ids,
            "mode": request.mode,
        })
    except gemini_service.GeminiConfigError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except psycopg.Error as error:
        logger.exception("Chat database operation failed for %s", request.chat_id)
        raise HTTPException(status_code=503, detail="Could not read or save chat data in Supabase.") from error
    except Exception as error:
        logger.exception("Chat workflow failed for %s", request.chat_id)
        raise HTTPException(status_code=502, detail="Chat generation failed; check the backend logs.") from error

    return {
        "chat_id": request.chat_id,
        "paper_ids": paper_ids,
        "answer": result["answer"],
        "sources": result["sources"],
        "turns": result["recent_turns"],
    }


@app.get("/chat/{chat_id}")
def get_chat(chat_id: str):
    """Load the rolling chat history for a browser-stored chat ID."""
    _require_database()
    try:
        conversation = database.get_conversation(chat_id)
    except psycopg.Error as error:
        logger.exception("Could not load chat %s", chat_id)
        raise HTTPException(status_code=503, detail="Could not load chat history from Supabase.") from error
    if conversation is None:
        return {"chat_id": chat_id, "paper_ids": [], "turns": []}
    return {
        "chat_id": chat_id,
        "paper_ids": conversation["selected_paper_ids"] or [],
        "turns": conversation["recent_turns"] or [],
    }

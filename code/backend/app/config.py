"""Application settings loaded from environment variables (backend/.env)."""

import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_DIR / ".env")

# Secrets: never hard-code these, set them in backend/.env
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
if GEMINI_API_KEY.startswith("your_"):
    GEMINI_API_KEY = ""  # the .env placeholder has not been replaced yet
DATABASE_URL = os.getenv("DATABASE_URL", "")

# Model names are configurable because Gemini model names change over time
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
GEMINI_VISION_MODEL = os.getenv("GEMINI_VISION_MODEL", "gemini-flash-latest")

# Must match the VECTOR(...) size of the chunks table
EMBEDDING_DIMENSIONS = 768

# Uploaded files are kept on disk for later page rendering / figure cropping
UPLOAD_DIR = BACKEND_DIR / "data" / "uploads"

# Upload limits
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "25"))
MAX_FILES_PER_UPLOAD = int(os.getenv("MAX_FILES_PER_UPLOAD", "20"))
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "100"))

# Chunking (sizes in words; ~600 words is roughly 800 tokens)
CHUNK_SIZE_WORDS = 600
CHUNK_OVERLAP_WORDS = 90

# A PDF page with fewer extracted characters than this is treated as scanned and sent to OCR
OCR_MIN_CHARS_PER_PAGE = 50

# Frontend origins allowed to call the API
CORS_ORIGINS = os.getenv(
    "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
).split(",")

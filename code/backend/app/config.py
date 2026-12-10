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
GEMINI_VISION_MODEL = os.getenv("GEMINI_VISION_MODEL", "gemini-3.6-flash")
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.6-flash")

# Must match the VECTOR(...) size of the chunks table
EMBEDDING_DIMENSIONS = 768

# Uploaded files are kept on disk for later page rendering / figure cropping
UPLOAD_DIR = BACKEND_DIR / "data" / "uploads"
# Cropped figure images, one sub-folder per paper
FIGURE_DIR = BACKEND_DIR / "data" / "figures"

# Upload limits
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "25"))
MAX_FILES_PER_UPLOAD = int(os.getenv("MAX_FILES_PER_UPLOAD", "20"))
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "100"))

# Chunking (sizes in words; ~600 words is roughly 800 tokens)
CHUNK_SIZE_WORDS = 600
CHUNK_OVERLAP_WORDS = 90

# A PDF page with fewer extracted characters than this is treated as scanned and sent to OCR
OCR_MIN_CHARS_PER_PAGE = 50

# Figures: regions smaller than this (in PDF points, 72 = 1 inch) are icons/logos and skipped.
# The per-paper cap protects the Gemini free-tier quota (one vision call per figure).
MIN_FIGURE_SIZE_PT = 60
MAX_FIGURES_PER_PAPER = 40
FIGURE_RENDER_DPI = 200

# Frontend origins allowed to call the API
CORS_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,https://hcl1-jade.vercel.app",
    ).split(",")
    if origin.strip()
]

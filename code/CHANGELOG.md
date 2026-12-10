# Changelog

### [10:06 AM] – Fix rules.md formatting

**Files Modified/Created:**
- `rules.md` – Repaired broken Markdown formatting in sections 5–10.
- `CHANGELOG.md` – Created changelog file as required by rules.md.

**Changes Made:**
- Restored proper headings, bullet lists, and numbered lists for sections 5–10.
- Removed stray indentation and a stray `:w` editor command.
- Fixed Git command spacing (`git reset --hard`, `git clean -fd`).
- Wrapped the changelog entry template in a code block so it renders as a template.
- No rule content was added or removed.

**Status:** Completed

### [11:26 AM] – Add Python dependency list

**Files Modified/Created:**
- `requirements.txt` – Created with the backend Python dependencies for ResearchIQ.

**Changes Made:**
- Added API server libs: fastapi, uvicorn[standard], python-multipart, python-dotenv.
- Added PDF processing: pymupdf (replaces pypdf from the earlier prototype).
- Added Gemini SDK (google-genai), LangGraph, psycopg[binary], pgvector, and pytest.
- Versions are not pinned yet; pin them after the first successful install.

**Status:** Completed

### [11:41 AM] – Create Python venv and pin dependency versions

**Files Modified/Created:**
- `requirements.txt` – Pinned each top-level package to the version installed and verified.

**Changes Made:**
- Created virtual environment at `e:\hcl\.venv` (outside the repo) using Python 3.11 (3.12 not installed on this machine).
- Installed all requirements; verified every package imports and `pip check` reports no broken requirements.
- Note: pymupdf 2.2 also installs pymupdf-layout, pymupdf4llm and onnxruntime as its own dependencies.

**Status:** Completed

### [01:24 PM] – Document problem and approach

**Files Modified/Created:**
- `APPROACH.md` – Created shared design summary (problem, stack, architecture, ingestion, retrieval, chat memory, security, evaluation, API, team split).

**Changes Made:**
- Recorded the agreed design decisions so teammates and their coding agents share the same context.
- No code or dependency changes.

**Status:** Completed

### [01:59 PM] – Multi-file upload, chunking and embedding pipeline (frontend + backend)

**Files Modified/Created:**
- `backend/app/__init__.py` – Created (package marker).
- `backend/app/config.py` – Created: loads `GEMINI_API_KEY`, `DATABASE_URL`, model names and limits from `backend/.env`.
- `backend/app/file_validation.py` – Created: allowed types (PDF, PNG, JPG, TXT, MD), magic-byte check, size limit.
- `backend/app/gemini_service.py` – Created: Gemini embeddings (768 dims, batched, document/query task types) and Gemini OCR, with retry/backoff on 429 and 5xx.
- `backend/app/extraction.py` – Created: per-page markdown via pymupdf4llm (multi-column order, headings, tables); near-empty PDF pages and images go to Gemini OCR.
- `backend/app/chunking.py` – Created: section-aware chunker (~600 words, 90-word overlap, never crosses a heading, keeps table line breaks, records page range and OCR flag).
- `backend/app/database.py` – Created: auto-creates `papers` and `chunks` tables (pgvector HNSW + full-text GIN indexes); stores chunks and embeddings.
- `backend/app/ingestion.py` – Created: background pipeline extract → chunk → embed → store, with status `queued/processing/ready/failed`.
- `backend/app/main.py` – Created: FastAPI app with CORS, `GET /health`, `POST /papers` (multi-file upload), `GET /papers`.
- `backend/tests/test_ingestion.py` – Created: 12 tests for validation, extraction, chunking and pipeline wiring.
- `backend/.env.example` – Created: template for required environment variables.
- `frontend/src/api.ts` – Created: typed API client using `VITE_API_URL`.
- `frontend/src/App.tsx` – Replaced Vite template with upload page (drag-and-drop, multi-file list, per-file results, papers table with status polling).
- `frontend/src/App.css` – Replaced template styles with upload page styles.
- `frontend/.env.example` – Created: template for `VITE_API_URL`.
- `requirements.txt` – Added `pymupdf4llm==2.2` (now imported directly; was already installed as a pymupdf dependency).
- `../.gitignore` (repo root) – Added `code/backend/data/` so uploaded files are not committed.

**Changes Made:**
- Users can upload several files of different types at once; each file is validated, de-duplicated by SHA-256 hash and queued separately.
- Duplicate uploads return the existing paper; re-uploading a previously failed file retries it.
- Papers left unfinished by a server restart are marked failed at startup.
- User-facing errors are generic; details go to the server log only.
- Local `backend/.env` and `frontend/.env.local` created with placeholders (both git-ignored).

**Status:** Pending Testing (unit tests pass; end-to-end with a real Gemini key and Postgres database not yet run)

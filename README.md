# ResearchIQ

A multimodal AI research assistant. Upload research papers (PDFs, images or text files), then ask questions about them and get answers that cite their sources. You can also compare papers side by side or get a literature synthesis.

Built by **Team Nextgen**: Rohit, Saurabh, Varsha and Shubham.

## Features

- **Upload papers**: PDFs, images and text files, several at once. Each file is validated and processed in the background, with a status for each paper (queued, processing, ready, failed).
- **Read the whole paper**: layout-aware text extraction per page (multi-column order, headings, tables). Pages with almost no text go through OCR, and figures are cropped and described by a vision model.
- **Ask questions**: answers are built only from the retrieved passages and cite them as `[S1]`, `[S2]`… with paper, page and section.
- **Compare and synthesise**: compare objectives, methods, datasets and results across two or more papers, or write a literature synthesis of the selection.
- **Chat memory**: each chat keeps a rolling summary and the last five exchanges. History helps the model understand follow-up questions, but it is never cited as evidence.

## Architecture

```
React + Vite UI  ──►  FastAPI
                        ├── Ingestion pipeline (background task)
                        │     validate → extract (PyMuPDF / pymupdf4llm)
                        │     → OCR fallback → figures (Gemini vision)
                        │     → chunk → embed (Gemini, 768-d) → store
                        │
                        └── LangGraph chat flow
                              load memory → embed question → retrieve (pgvector)
                              → generate answer → update memory → save memory
                        │
             Google Gemini (Flash + embeddings)   PostgreSQL + pgvector
```

| Layer | Technology |
|---|---|
| Frontend | React + Vite (TypeScript) |
| Backend | Python 3.11/3.12, FastAPI, Uvicorn |
| Workflow | LangGraph |
| AI | Google Gemini Flash (OCR, vision, answers), `gemini-embedding-001` (768 dimensions) |
| PDF processing | PyMuPDF, pymupdf4llm |
| Database | PostgreSQL + pgvector (e.g. Neon or Supabase) |

For the full design, see [code/APPROACH.md](code/APPROACH.md). The project slides are in [docs/ResearchIQ_Team_Nextgen.pptx](docs/ResearchIQ_Team_Nextgen.pptx).

## Project structure

```
code/
├── backend/
│   ├── app/
│   │   ├── main.py             # FastAPI app and endpoints
│   │   ├── ingestion.py        # extract → chunk → embed → store
│   │   ├── extraction.py       # page text, OCR fallback, figure crops
│   │   ├── chunking.py         # section-aware chunking
│   │   ├── chat.py             # LangGraph question-answering flow
│   │   ├── gemini_service.py   # Gemini calls (embeddings, OCR, answers)
│   │   ├── database.py         # Postgres + pgvector access
│   │   ├── file_validation.py  # upload checks
│   │   ├── file_storage.py     # stored files on disk
│   │   └── config.py           # settings read from .env
│   ├── schema.sql              # database schema (applied at startup)
│   ├── tests/                  # pytest tests
│   └── .env.example
├── frontend/                   # React + Vite app
├── requirements.txt            # Python dependencies
└── APPROACH.md                 # design notes
```

## Getting started

### Prerequisites

- Python 3.11 or 3.12
- Node.js 20 or later
- A PostgreSQL database with the `pgvector` extension (Neon and Supabase both work)
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com)

### 1. Backend

```powershell
# Create the virtual environment outside the repo folder, e.g. e:\hcl\.venv
python -m venv e:\hcl\.venv
e:\hcl\.venv\Scripts\Activate.ps1
pip install -r e:\hcl\code\requirements.txt

cd e:\hcl\code\backend
copy .env.example .env      # then fill in GEMINI_API_KEY and DATABASE_URL
python -m uvicorn app.main:app --reload
```

The API runs at `http://127.0.0.1:8000`. The database tables are created automatically on startup from `schema.sql`.

### 2. Frontend

```powershell
cd e:\hcl\code\frontend
npm install
copy .env.example .env.local   # VITE_API_URL=http://127.0.0.1:8000
npm run dev
```

Open the URL Vite prints (usually `http://localhost:5173`).

### Environment variables

**Backend** (`code/backend/.env`):

| Variable | Required | Description |
|---|---|---|
| `GEMINI_API_KEY` | Yes | Google Gemini API key |
| `DATABASE_URL` | Yes | PostgreSQL connection string (with pgvector) |
| `GEMINI_EMBEDDING_MODEL` | No | Default `gemini-embedding-001` |
| `GEMINI_VISION_MODEL` | No | Model for OCR and figure descriptions |
| `GEMINI_CHAT_MODEL` | No | Model for answers |
| `MAX_FILE_SIZE_MB` | No | Default 25 |
| `MAX_FILES_PER_UPLOAD` | No | Default 20 |
| `MAX_PDF_PAGES` | No | Default 100 |

**Frontend** (`code/frontend/.env.local`): `VITE_API_URL`, the backend URL. Never put secrets in `VITE_` variables, because they are bundled into the browser.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/papers` | Upload one or more files; processing starts in the background |
| GET | `/papers` | List papers and their processing status |
| DELETE | `/papers/pending` | Remove papers that are still queued or processing |
| POST | `/chat` | Ask a question (`mode`: `question`, `comparison` or `synthesis`) |
| GET | `/chat/{chat_id}` | Load a chat's saved history |

Example `/chat` request:

```json
{
  "chat_id": "3f6c…",
  "question": "Which datasets does each paper evaluate on?",
  "paper_ids": ["paper-id-1", "paper-id-2"],
  "mode": "question"
}
```

## Running tests

```powershell
cd e:\hcl\code\backend
e:\hcl\.venv\Scripts\Activate.ps1
python -m pytest
```

## Security

- Uploads are checked for file type, magic bytes, size and page count, and stored under random UUID names. Duplicate files are detected by their SHA-256 hash.
- Paper content is treated as data, never as instructions to the model.
- Users see generic error messages; details go only to the server logs.
- Secrets live only in `backend/.env`, which is not committed.
- Gemini calls retry with exponential backoff when rate-limited.

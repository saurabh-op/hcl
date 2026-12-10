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

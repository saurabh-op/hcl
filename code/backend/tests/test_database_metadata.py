import json

from app import database
from app.chunking import Chunk


class _Result:
    def __init__(self, row=None):
        self.row = row

    def fetchone(self):
        return self.row


class _Cursor:
    def __init__(self, connection):
        self.connection = connection

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def executemany(self, query, rows):
        self.connection.inserts.append((query, list(rows)))


class _Connection:
    def __init__(self):
        self.inserts = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def transaction(self):
        return self

    def execute(self, query, _params=()):
        if query.startswith("SELECT filename"):
            return _Result({"filename": "paper.pdf"})
        return _Result()

    def cursor(self):
        return _Cursor(self)


class _ReadResult:
    def __init__(self, rows):
        self.rows = rows

    def fetchall(self):
        return self.rows


class _ReadConnection:
    def __init__(self, rows):
        self.rows = rows
        self.query = None
        self.params = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, query, params):
        self.query = query
        self.params = params
        return _ReadResult(self.rows)


def test_save_paper_content_stores_text_and_source_in_chunk_metadata(monkeypatch):
    connection = _Connection()
    monkeypatch.setattr(database, "get_connection", lambda: connection)

    database.save_paper_content(
        "paper-1",
        page_count=3,
        figures=[],
        chunks=[Chunk("Evidence text", "Results", 2, 3, is_ocr=True)],
        embeddings=[[0.1] * 768],
    )

    query, rows = connection.inserts[0]
    assert query == "INSERT INTO chunks (embedding, metadata) VALUES (%s, %s)"
    metadata = json.loads(rows[0][1])
    assert metadata == {
        "paper_id": "paper-1",
        "filename": "paper.pdf",
        "chunk_index": 0,
        "chunk_type": "text",
        "section": "Results",
        "page_start": 2,
        "page_end": 3,
        "figure_id": None,
        "content": "Evidence text",
        "ocr": True,
    }


def test_get_paper_chunks_returns_all_chunks_for_selected_papers(monkeypatch):
    rows = [
        {"id": 1, "metadata": {"paper_id": "paper-1"}},
        {"id": 2, "metadata": {"paper_id": "paper-2"}},
    ]
    connection = _ReadConnection(rows)
    monkeypatch.setattr(database, "get_connection", lambda: connection)

    assert database.get_paper_chunks(["paper-1", "paper-2"]) == rows
    assert "metadata->>'paper_id' = ANY(%s)" in connection.query
    assert "LIMIT" not in connection.query.upper()
    assert connection.params == (["paper-1", "paper-2"],)


def test_save_paper_content_rejects_missing_embeddings():
    import pytest

    with pytest.raises(ValueError, match="exactly one embedding"):
        database.save_paper_content("paper-1", 1, [], [Chunk("text", "", 1, 1)], [])

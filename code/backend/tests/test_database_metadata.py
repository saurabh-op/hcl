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


def test_save_paper_content_rejects_missing_embeddings():
    import pytest

    with pytest.raises(ValueError, match="exactly one embedding"):
        database.save_paper_content("paper-1", 1, [], [Chunk("text", "", 1, 1)], [])

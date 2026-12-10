from app import database, main


class _Result:
    def __init__(self, rows=None):
        self.rows = rows or []

    def fetchall(self):
        return self.rows


class _Connection:
    def __init__(self, pending):
        self.pending = pending
        self.statements = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def transaction(self):
        return self

    def execute(self, query, params=()):
        self.statements.append((query, params))
        if query.startswith("SELECT id, stored_path, status"):
            return _Result(self.pending)
        return _Result()


def test_clear_pending_papers_deletes_only_pending_rows_and_chunks(monkeypatch):
    pending = [
        {"id": "paper-1", "stored_path": "one.pdf", "status": "queued"},
        {"id": "paper-2", "stored_path": "two.pdf", "status": "processing"},
    ]
    connection = _Connection(pending)
    monkeypatch.setattr(database, "get_connection", lambda: connection)

    cleared = database.clear_pending_papers()

    assert cleared == pending
    chunk_delete = connection.statements[1]
    paper_delete = connection.statements[2]
    assert "metadata->>'paper_id' = ANY(%s)" in chunk_delete[0]
    assert chunk_delete[1] == (["paper-1", "paper-2"],)
    assert "status IN ('queued', 'processing')" in paper_delete[0]
    assert paper_delete[1] == (["paper-1", "paper-2"],)


def test_clear_pending_endpoint_cleans_files_and_reports_processing(monkeypatch):
    pending = [
        {"id": "paper-1", "stored_path": "one.pdf", "status": "queued"},
        {"id": "paper-2", "stored_path": "two.pdf", "status": "processing"},
    ]
    removed = []
    monkeypatch.setattr(main, "database_ready", True)
    monkeypatch.setattr(database, "clear_pending_papers", lambda: pending)
    monkeypatch.setattr(
        main,
        "remove_paper_files",
        lambda paper_id, path: removed.append((paper_id, path)) or [],
    )

    response = main.clear_pending_papers()

    assert response == {"cleared_count": 2, "processing_count": 1, "cleanup_failures": 0}
    assert removed == [("paper-1", "one.pdf"), ("paper-2", "two.pdf")]

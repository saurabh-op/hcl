from uuid import uuid4

from app import config
from app.file_storage import remove_paper_files


def test_remove_paper_files_deletes_only_that_papers_upload_and_figures(tmp_path, monkeypatch):
    paper_id = str(uuid4())
    upload_root = tmp_path / "uploads"
    figure_root = tmp_path / "figures"
    upload_root.mkdir()
    (figure_root / paper_id).mkdir(parents=True)
    upload = upload_root / f"{paper_id}.pdf"
    figure = figure_root / paper_id / "figure-1.png"
    upload.write_bytes(b"pdf")
    figure.write_bytes(b"image")
    unrelated = upload_root / "keep.pdf"
    unrelated.write_bytes(b"keep")
    monkeypatch.setattr(config, "UPLOAD_DIR", upload_root)
    monkeypatch.setattr(config, "FIGURE_DIR", figure_root)

    failures = remove_paper_files(paper_id, str(upload))

    assert failures == []
    assert not upload.exists()
    assert not figure.parent.exists()
    assert unrelated.exists()

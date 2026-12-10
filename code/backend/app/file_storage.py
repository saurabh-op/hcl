"""Safe cleanup of a paper's server-side files."""

import logging
import shutil
from pathlib import Path
from uuid import UUID

from app import config

logger = logging.getLogger(__name__)


def remove_paper_files(paper_id: str, stored_path: str) -> list[str]:
    """Remove a stored upload and its figure directory, refusing paths outside storage roots."""
    failures = []
    upload_root = config.UPLOAD_DIR.resolve()
    upload_path = Path(stored_path).resolve()
    if upload_path.parent != upload_root:
        logger.error("Refusing to remove upload outside the configured upload directory")
        failures.append("upload")
    else:
        try:
            upload_path.unlink(missing_ok=True)
        except OSError:
            logger.exception("Could not remove uploaded file for paper %s", paper_id)
            failures.append("upload")

    try:
        safe_paper_id = str(UUID(paper_id))
    except ValueError:
        logger.error("Refusing figure cleanup for invalid paper id")
        failures.append("figures")
    else:
        figure_root = config.FIGURE_DIR.resolve()
        figure_path = (config.FIGURE_DIR / safe_paper_id).resolve()
        if figure_path.parent != figure_root:
            logger.error("Refusing to remove figure directory outside the configured figure directory")
            failures.append("figures")
        elif figure_path.exists():
            try:
                shutil.rmtree(figure_path)
            except OSError:
                logger.exception("Could not remove figure files for paper %s", paper_id)
                failures.append("figures")
    return failures

"""Validation of uploaded files: extension, real file content (magic bytes) and size."""

from pathlib import Path

from app import config

# Supported extensions mapped to the file type used by the ingestion pipeline
SUPPORTED_EXTENSIONS = {
    ".pdf": "pdf",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".txt": "text",
    ".md": "text",
}

IMAGE_MIME_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


class FileValidationError(Exception):
    """Raised when an uploaded file is rejected. The message is safe to show to users."""


def _content_matches_type(file_type: str, extension: str, content: bytes) -> bool:
    """Check the file's leading bytes so a renamed file cannot pass as another type."""
    if file_type == "pdf":
        return content.startswith(b"%PDF")
    if file_type == "image":
        if extension == ".png":
            return content.startswith(b"\x89PNG\r\n\x1a\n")
        return content.startswith(b"\xff\xd8\xff")  # JPEG
    if file_type == "text":
        try:
            content.decode("utf-8")
            return True
        except UnicodeDecodeError:
            return False
    return False


def validate_upload(filename: str, content: bytes) -> str:
    """Validate one uploaded file and return its file type ("pdf", "image" or "text")."""
    extension = Path(filename or "").suffix.lower()
    file_type = SUPPORTED_EXTENSIONS.get(extension)
    if file_type is None:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise FileValidationError(f"Unsupported file type. Allowed: {allowed}")

    if len(content) == 0:
        raise FileValidationError("The file is empty.")

    max_bytes = config.MAX_FILE_SIZE_MB * 1024 * 1024
    if len(content) > max_bytes:
        raise FileValidationError(f"File is larger than {config.MAX_FILE_SIZE_MB} MB.")

    if not _content_matches_type(file_type, extension, content):
        raise FileValidationError("File content does not match its extension.")

    return file_type

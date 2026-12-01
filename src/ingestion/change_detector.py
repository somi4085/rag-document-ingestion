
from src.deduplication.document_deduplicator import generate_content_hash


def detect_document_change(
    text: str,
    previous_hash: str | None = None
) -> dict:

    if not isinstance(text, str):
        raise TypeError("Document text must be a string")

    if not text.strip():
        raise ValueError("Document text cannot be empty")

    current_hash = generate_content_hash(text)

    if previous_hash is None:
        status = "new"

    elif current_hash == previous_hash:
        status = "unchanged"

    else:
        status = "modified"

    return {
        "status": status,
        "current_hash": current_hash,
        "previous_hash": previous_hash,
        "has_changed": status != "unchanged"
    }

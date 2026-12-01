
import json
import os

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REGISTRY_PATH = PROJECT_ROOT / "data" / "document_registry.json"


def load_document_registry(registry_path=REGISTRY_PATH):

    registry_path = Path(registry_path)

    if not registry_path.exists():
        return {"documents": {}}

    with registry_path.open("r", encoding="utf-8") as file:
        registry = json.load(file)

    if not isinstance(registry, dict):
        raise ValueError("Invalid registry format")

    if not isinstance(registry.get("documents"), dict):
        raise ValueError("Invalid documents registry")

    return registry


def save_document_registry(registry, registry_path=REGISTRY_PATH):

    if not isinstance(registry, dict):
        raise TypeError("Registry must be a dictionary")

    if not isinstance(registry.get("documents"), dict):
        raise ValueError("Invalid documents registry")

    registry_path = Path(registry_path)

    registry_path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = registry_path.with_suffix(".tmp")

    try:
        with temp_path.open("w", encoding="utf-8") as file:
            json.dump(registry, file, indent=4)

        os.replace(temp_path, registry_path)

    finally:
        if temp_path.exists():
            temp_path.unlink()



def get_document_record(registry, document_path):

    if not isinstance(registry, dict):
        raise TypeError("Registry must be a dictionary")

    if not isinstance(registry.get("documents"), dict):
        raise ValueError("Invalid documents registry")

    if not isinstance(document_path, (str, Path)):
        raise TypeError("Document path must be a string or Path")

    if not str(document_path).strip():
        raise ValueError("Document path cannot be empty")

    normalized_path = os.path.normcase(
        str(Path(document_path).resolve())
    )

    return registry["documents"].get(normalized_path)


def update_document_record(
    registry,
    document_path,
    content_hash,
    document_id
):

    if not isinstance(registry, dict):
        raise TypeError("Registry must be a dictionary")

    if not isinstance(registry.get("documents"), dict):
        raise ValueError("Invalid documents registry")

    if not isinstance(document_path, (str, Path)):
        raise TypeError("Document path must be a string or Path")

    if not str(document_path).strip():
        raise ValueError("Document path cannot be empty")

    if not isinstance(content_hash, str) or not content_hash.strip():
        raise ValueError("Content hash must be a non-empty string")

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("Document ID must be a non-empty string")

    normalized_path = os.path.normcase(
        str(Path(document_path).resolve())
    )

    record = {
        "content_hash": content_hash,
        "document_id": document_id
    }

    registry["documents"][normalized_path] = record

    return record

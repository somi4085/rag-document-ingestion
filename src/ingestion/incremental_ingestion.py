
import os
from pathlib import Path
from uuid import uuid4

from src.ingestion.change_detector import detect_document_change
from src.ingestion.document_registry import (
    REGISTRY_PATH,
    load_document_registry,
    save_document_registry,
    get_document_record,
    update_document_record
)
from src.vector_store.chroma_store import replace_document_chunks


def ingest_document_incrementally(
    collection,
    document_path,
    text,
    chunk_builder,
    registry_path=REGISTRY_PATH
):

    if not callable(chunk_builder):
        raise TypeError("Chunk builder must be callable")

    registry = load_document_registry(registry_path)

    previous_record = get_document_record(
        registry,
        document_path
    )

    previous_hash = None
    pending_operation = False

    if previous_record is not None:

        previous_hash = previous_record.get("content_hash")
        document_id = previous_record.get("document_id")

        if not document_id:
            raise ValueError("Invalid previous document record")

        pending_operation = previous_record.get("pending_hash") is not None

    else:
        document_id = str(uuid4())

    change_result = detect_document_change(
        text,
        previous_hash
    )

    if change_result["status"] == "unchanged" and not pending_operation:

        return {
            "status": "unchanged",
            "document_id": document_id,
            "inserted_count": 0,
            "deleted_count": 0
        }

    chunks = chunk_builder(text, document_id)

    if not isinstance(chunks, list):
        raise TypeError("Chunk builder must return a list")

    if not chunks:
        raise ValueError("Chunk builder returned no chunks")

    for chunk in chunks:

        if not isinstance(chunk, dict):
            raise TypeError("Each chunk must be a dictionary")

        chunk["document_id"] = document_id

    normalized_path = os.path.normcase(
        str(Path(document_path).resolve())
    )

    
    previous_content_hash = (
        previous_record.get("content_hash")
        if previous_record is not None
        else None
    )

    registry["documents"][normalized_path] = {
        "content_hash": previous_content_hash,
        "document_id": document_id,
        "pending_hash": change_result["current_hash"]
    }

    save_document_registry(
        registry,
        registry_path
    )

   
    storage_result = replace_document_chunks(
        collection,
        document_id,
        chunks
    )

    update_document_record(
        registry,
        document_path,
        change_result["current_hash"],
        document_id
    )

    save_document_registry(
        registry,
        registry_path
    )

    return {
        "status": (
            "recovered"
            if pending_operation
            else change_result["status"]
        ),
        "document_id": document_id,
        "inserted_count": storage_result["inserted_count"],
        "deleted_count": storage_result["deleted_count"]
    }



def delete_document_incrementally(
    collection,
    document_path,
    registry_path=REGISTRY_PATH
):

    if not isinstance(document_path, (str, Path)):
        raise TypeError("Document path must be a string or Path")

    if not str(document_path).strip():
        raise ValueError("Document path cannot be empty")

    
    registry = load_document_registry(registry_path)

    normalized_path = os.path.normcase(
        str(Path(document_path).resolve())
    )

    
    record = registry["documents"].get(normalized_path)

    if record is None:
        return {
            "status": "not_found",
            "deleted_count": 0
        }

    document_id = record.get("document_id")

    if not document_id:
        raise ValueError("Invalid document record")

    
    record["pending_delete"] = True

    save_document_registry(
        registry,
        registry_path
    )

    existing_records = collection.get(
        where={"document_id": document_id},
        include=[]
    )

    existing_ids = existing_records["ids"]

   
    if existing_ids:
        collection.delete(ids=existing_ids)


    registry["documents"].pop(normalized_path)

    save_document_registry(
        registry,
        registry_path
    )

    return {
        "status": "deleted",
        "document_id": document_id,
        "deleted_count": len(existing_ids)
    }

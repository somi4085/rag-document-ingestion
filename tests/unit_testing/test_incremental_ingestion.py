
import chromadb
import numpy as np
import pytest

from src.vector_store.chroma_store import create_chroma_collection
from src.ingestion.incremental_ingestion import (
    ingest_document_incrementally,
    load_document_registry,
    delete_document_incrementally
    
)
import src.ingestion.incremental_ingestion as incremental_module
from src.vector_store.chroma_store import replace_document_chunks

def create_test_collection(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path))
    return create_chroma_collection(client)



def create_test_chunk_builder():
    def chunk_builder(text, document_id):

        words = text.split()
        chunks = []

        for index, word in enumerate(words):
            chunks.append({
                "chunk_id": index,
                "document_id": document_id,
                "text": word,
                "start_word": index,
                "end_word": index + 1,
                "chunk_size": 1,
                "embedding": np.ones(384, dtype=np.float32)
            })

        return chunks

    return chunk_builder


def test_ingest_new_document(tmp_path):
    collection = create_test_collection(tmp_path)
    document_path = tmp_path / "company_policy.txt"
    registry_path = tmp_path / "registry.json"

    result = ingest_document_incrementally(
        collection,
        document_path,
        "company policy",
        create_test_chunk_builder(),
        registry_path
    )

    assert result["status"] == "new"
    assert result["inserted_count"] == 2
    assert result["deleted_count"] == 0

    records = collection.get(include=["documents"])

    assert len(records["ids"]) == 2


def test_skip_unchanged_document(tmp_path):
    collection = create_test_collection(tmp_path)
    document_path = tmp_path / "company_policy.txt"
    registry_path = tmp_path / "registry.json"

    chunk_builder = create_test_chunk_builder()
    builder_calls = []

    def tracked_chunk_builder(text, document_id):
        builder_calls.append(text)
        return chunk_builder(text, document_id)

    first_result = ingest_document_incrementally(
        collection,
        document_path,
        "company policy",
        tracked_chunk_builder,
        registry_path
    )

    second_result = ingest_document_incrementally(
        collection,
        document_path,
        "company policy",
        tracked_chunk_builder,
        registry_path
    )

    assert first_result["status"] == "new"
    assert second_result["status"] == "unchanged"
    assert first_result["document_id"] == second_result["document_id"]
    assert len(builder_calls) == 1

    records = collection.get(include=[])

    assert len(records["ids"]) == 2


def test_update_modified_document(tmp_path):
    collection = create_test_collection(tmp_path)
    document_path = tmp_path / "company_policy.txt"
    registry_path = tmp_path / "registry.json"

    chunk_builder = create_test_chunk_builder()

    first_result = ingest_document_incrementally(
        collection,
        document_path,
        "company policy updated",
        chunk_builder,
        registry_path
    )

    second_result = ingest_document_incrementally(
        collection,
        document_path,
        "company policy",
        chunk_builder,
        registry_path
    )

    assert first_result["status"] == "new"
    assert second_result["status"] == "modified"

    assert first_result["document_id"] == second_result["document_id"]

    assert second_result["inserted_count"] == 2
    assert second_result["deleted_count"] == 1

    records = collection.get(
        where={"document_id": second_result["document_id"]},
        include=["documents"]
    )

    assert len(records["ids"]) == 2
    assert set(records["documents"]) == {"company", "policy"}


def test_failed_chunk_generation_does_not_update_registry(tmp_path):
    collection = create_test_collection(tmp_path)
    document_path = tmp_path / "company_policy.txt"
    registry_path = tmp_path / "registry.json"

    def failing_chunk_builder(text, document_id):
        return []

    with pytest.raises(ValueError):
        ingest_document_incrementally(
            collection,
            document_path,
            "company policy",
            failing_chunk_builder,
            registry_path
        )

    assert not registry_path.exists()

    records = collection.get(include=[])

    assert len(records["ids"]) == 0



def test_recover_after_chroma_storage_failure(tmp_path, monkeypatch):
    collection = create_test_collection(tmp_path)
    document_path = tmp_path / "company_policy.txt"
    registry_path = tmp_path / "registry.json"

    original_replace = incremental_module.replace_document_chunks

    def failing_replace(*args, **kwargs):
        raise RuntimeError("Simulated ChromaDB failure")

    monkeypatch.setattr(
        incremental_module,
        "replace_document_chunks",
        failing_replace
    )

    with pytest.raises(RuntimeError):
        ingest_document_incrementally(
            collection,
            document_path,
            "company policy",
            create_test_chunk_builder(),
            registry_path
        )

    registry = load_document_registry(registry_path)

    record = registry["documents"][
        str(document_path.resolve()).lower()
    ]

    assert record["pending_hash"] is not None
    assert record["document_id"]

    failed_document_id = record["document_id"]

    monkeypatch.setattr(
        incremental_module,
        "replace_document_chunks",
        original_replace
    )

    result = ingest_document_incrementally(
        collection,
        document_path,
        "company policy",
        create_test_chunk_builder(),
        registry_path
    )

    assert result["status"] == "recovered"
    assert result["document_id"] == failed_document_id

    updated_registry = load_document_registry(registry_path)

    updated_record = updated_registry["documents"][
        str(document_path.resolve()).lower()
    ]

    assert "pending_hash" not in updated_record
    assert updated_record["document_id"] == failed_document_id

    records = collection.get(
        where={"document_id": failed_document_id},
        include=[]
    )

    assert len(records["ids"]) == 2


def test_recover_after_registry_commit_failure(tmp_path, monkeypatch):
    collection = create_test_collection(tmp_path)
    document_path = tmp_path / "company_policy.txt"
    registry_path = tmp_path / "registry.json"

    original_save = incremental_module.save_document_registry
    save_calls = {"count": 0}

    def failing_commit(registry, path):
        save_calls["count"] += 1

        if save_calls["count"] == 2:
            raise OSError("Simulated registry commit failure")

        return original_save(registry, path)

    monkeypatch.setattr(
        incremental_module,
        "save_document_registry",
        failing_commit
    )

    with pytest.raises(OSError):
        ingest_document_incrementally(
            collection,
            document_path,
            "company policy",
            create_test_chunk_builder(),
            registry_path
        )

    pending_registry = load_document_registry(registry_path)

    record = pending_registry["documents"][
        str(document_path.resolve()).lower()
    ]

    failed_document_id = record["document_id"]

    assert record["pending_hash"] is not None

    monkeypatch.setattr(
        incremental_module,
        "save_document_registry",
        original_save
    )

    result = ingest_document_incrementally(
        collection,
        document_path,
        "company policy",
        create_test_chunk_builder(),
        registry_path
    )

    assert result["status"] == "recovered"
    assert result["document_id"] == failed_document_id

    final_registry = load_document_registry(registry_path)

    final_record = final_registry["documents"][
        str(document_path.resolve()).lower()
    ]

    assert "pending_hash" not in final_record

    records = collection.get(
        where={"document_id": failed_document_id},
        include=[]
    )

    assert len(records["ids"]) == 2


def test_delete_existing_document(tmp_path):
    collection = create_test_collection(tmp_path)
    document_path = tmp_path / "company_policy.txt"
    registry_path = tmp_path / "registry.json"

    ingest_document_incrementally(
        collection,
        document_path,
        "company policy",
        create_test_chunk_builder(),
        registry_path
    )

    result = delete_document_incrementally(
        collection,
        document_path,
        registry_path
    )

    assert result["status"] == "deleted"
    assert result["deleted_count"] == 2

    records = collection.get(include=[])
    assert len(records["ids"]) == 0

    registry = load_document_registry(registry_path)
    assert registry["documents"] == {}


def test_delete_non_existing_document(tmp_path):
    collection = create_test_collection(tmp_path)
    document_path = tmp_path / "missing.txt"
    registry_path = tmp_path / "registry.json"

    result = delete_document_incrementally(
        collection,
        document_path,
        registry_path
    )

    assert result["status"] == "not_found"
    assert result["deleted_count"] == 0


def test_reject_invalid_document_path_for_deletion(tmp_path):
    collection = create_test_collection(tmp_path)
    registry_path = tmp_path / "registry.json"

    with pytest.raises(ValueError):
        delete_document_incrementally(
            collection,
            "",
            registry_path
        )


def test_recover_after_registry_deletion_commit_failure(
    tmp_path,
    monkeypatch
):
    collection = create_test_collection(tmp_path)
    document_path = tmp_path / "company_policy.txt"
    registry_path = tmp_path / "registry.json"

    ingest_document_incrementally(
        collection,
        document_path,
        "company policy",
        create_test_chunk_builder(),
        registry_path
    )

    original_save = incremental_module.save_document_registry
    save_calls = {"count": 0}

    def failing_commit(registry, path):
        save_calls["count"] += 1

        if save_calls["count"] == 2:
            raise OSError("Simulated registry commit failure")

        return original_save(registry, path)

    monkeypatch.setattr(
        incremental_module,
        "save_document_registry",
        failing_commit
    )

    with pytest.raises(OSError):
        delete_document_incrementally(
            collection,
            document_path,
            registry_path
        )

    registry = load_document_registry(registry_path)
    normalized_path = str(document_path.resolve()).lower()

    assert registry["documents"][normalized_path]["pending_delete"] is True

    records = collection.get(include=[])
    assert len(records["ids"]) == 0

    monkeypatch.setattr(
        incremental_module,
        "save_document_registry",
        original_save
    )

    result = delete_document_incrementally(
        collection,
        document_path,
        registry_path
    )

    assert result["status"] == "deleted"
    assert result["deleted_count"] == 0

    final_registry = load_document_registry(registry_path)
    assert final_registry["documents"] == {}

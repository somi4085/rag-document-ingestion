
import json
import pytest

from src.ingestion.document_registry import (
    load_document_registry,
    save_document_registry
)


def test_load_registry_when_file_does_not_exist(tmp_path):
    registry_path = tmp_path / "registry.json"

    result = load_document_registry(registry_path)

    assert result == {"documents": {}}


def test_save_and_load_registry(tmp_path):
    registry_path = tmp_path / "registry.json"

    registry = {
        "documents": {
            "company_policy.pdf": {
                "content_hash": "abc123",
                "document_id": "doc_001"
            }
        }
    }

    save_document_registry(registry, registry_path)

    result = load_document_registry(registry_path)

    assert result == registry


def test_save_registry_creates_parent_directory(tmp_path):
    registry_path = tmp_path / "nested" / "data" / "registry.json"

    registry = {"documents": {}}

    save_document_registry(registry, registry_path)

    assert registry_path.exists()


def test_load_invalid_json(tmp_path):
    registry_path = tmp_path / "registry.json"
    registry_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        load_document_registry(registry_path)


def test_load_invalid_registry_structure(tmp_path):
    registry_path = tmp_path / "registry.json"

    registry_path.write_text(
        json.dumps({"files": {}}),
        encoding="utf-8"
    )

    with pytest.raises(ValueError):
        load_document_registry(registry_path)


def test_save_registry_rejects_non_dictionary():
    with pytest.raises(TypeError):
        save_document_registry([])


def test_save_registry_rejects_invalid_documents():
    registry = {"documents": []}

    with pytest.raises(ValueError):
        save_document_registry(registry)


from src.ingestion.document_registry import (
    get_document_record,
    update_document_record
)


def test_get_existing_document_record():
    registry = {"documents": {}}

    update_document_record(
        registry,
        "company_policy.pdf",
        "hash_123",
        "doc_001"
    )

    result = get_document_record(registry, "company_policy.pdf")

    assert result["content_hash"] == "hash_123"
    assert result["document_id"] == "doc_001"


def test_get_non_existing_document_record():
    registry = {"documents": {}}

    result = get_document_record(registry, "new_document.pdf")

    assert result is None


def test_update_existing_document_preserves_document_id():
    registry = {"documents": {}}

    update_document_record(
        registry,
        "company_policy.pdf",
        "old_hash",
        "doc_001"
    )

    update_document_record(
        registry,
        "company_policy.pdf",
        "new_hash",
        "doc_001"
    )

    result = get_document_record(registry, "company_policy.pdf")

    assert result["content_hash"] == "new_hash"
    assert result["document_id"] == "doc_001"


def test_reject_empty_document_path():
    registry = {"documents": {}}

    with pytest.raises(ValueError):
        update_document_record(registry, "", "hash_123", "doc_001")


def test_reject_empty_content_hash():
    registry = {"documents": {}}

    with pytest.raises(ValueError):
        update_document_record(
            registry, "company_policy.pdf", "", "doc_001"
        )

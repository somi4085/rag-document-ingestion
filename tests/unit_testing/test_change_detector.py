
import pytest

from src.ingestion.change_detector import detect_document_change
from src.deduplication.document_deduplicator import generate_content_hash


def test_detect_new_document():
    result = detect_document_change("Hello world")

    assert result["status"] == "new"
    assert result["has_changed"] is True
    assert result["previous_hash"] is None


def test_detect_unchanged_document():
    text = "Hello world"
    previous_hash = generate_content_hash(text)

    result = detect_document_change(text, previous_hash)

    assert result["status"] == "unchanged"
    assert result["has_changed"] is False
    assert result["current_hash"] == previous_hash


def test_detect_modified_document():
    previous_hash = generate_content_hash("Old content")

    result = detect_document_change("New content", previous_hash)

    assert result["status"] == "modified"
    assert result["has_changed"] is True
    assert result["current_hash"] != previous_hash


def test_reject_invalid_text_type():
    with pytest.raises(TypeError):
        detect_document_change(None)


def test_reject_empty_text():
    with pytest.raises(ValueError):
        detect_document_change("   ")

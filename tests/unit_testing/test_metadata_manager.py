
import pytest

from src.metadata.metadata_manager import create_document_metadata


@pytest.fixture
def sample_file_record():
    return {
        "file_name": "machine_learning.pdf",
        "file_path": "data/machine_learning.pdf",
        "extension": ".PDF",
        "file_size": 2048000
    }


def test_create_document_metadata(sample_file_record):
    result = create_document_metadata(sample_file_record, 50)

    assert result["file_name"] == "machine_learning.pdf"
    assert result["file_path"] == "data/machine_learning.pdf"
    assert result["file_type"] == "pdf"
    assert result["file_size"] == 2048000
    assert result["total_chunks"] == 50
    assert result["ingestion_status"] == "success"
    assert result["document_id"]
    assert result["created_at"]


def test_document_id_is_unique(sample_file_record):
    result1 = create_document_metadata(sample_file_record, 50)
    result2 = create_document_metadata(sample_file_record, 50)

    assert result1["document_id"] != result2["document_id"]


def test_missing_required_field(sample_file_record):
    del sample_file_record["file_name"]

    with pytest.raises(ValueError):
        create_document_metadata(sample_file_record, 50)


def test_invalid_file_record_type():
    with pytest.raises(TypeError):
        create_document_metadata("invalid", 50)


def test_negative_total_chunks(sample_file_record):
    with pytest.raises(ValueError):
        create_document_metadata(sample_file_record, -1)


def test_file_type_normalization(sample_file_record):
    result = create_document_metadata(sample_file_record, 50)

    assert result["file_type"] == "pdf"


def test_custom_ingestion_status(sample_file_record):
    result = create_document_metadata(
        sample_file_record,
        total_chunks=50,
        ingestion_status="partial_success"
    )

    assert result["ingestion_status"] == "partial_success"



from src.metadata.metadata_manager import create_chunk_metadata


def test_create_chunk_metadata():
    chunk = {
        "chunk_id": 0,
        "text": "Python is a programming language",
        "start_word": 0,
        "end_word": 100
    }

    result = create_chunk_metadata(chunk, "doc-123")

    assert result["chunk_id"] == 0
    assert result["document_id"] == "doc-123"
    assert result["start_word"] == 0
    assert result["end_word"] == 100
    assert result["chunk_size"] == 100


def test_chunk_metadata_preserves_document_id():
    chunk = {
        "chunk_id": 1,
        "text": "Sample text",
        "start_word": 80,
        "end_word": 180
    }

    result = create_chunk_metadata(chunk, "doc-456")

    assert result["document_id"] == "doc-456"


def test_chunk_size_calculation():
    chunk = {
        "chunk_id": 2,
        "text": "Sample text",
        "start_word": 160,
        "end_word": 250
    }

    result = create_chunk_metadata(chunk, "doc-123")

    assert result["chunk_size"] == 90


def test_missing_required_chunk_field():
    chunk = {
        "chunk_id": 0,
        "text": "Sample text",
        "start_word": 0
    }

    with pytest.raises(ValueError):
        create_chunk_metadata(chunk, "doc-123")


def test_invalid_chunk_type():
    with pytest.raises(TypeError):
        create_chunk_metadata("invalid", "doc-123")


def test_empty_document_id():
    chunk = {
        "chunk_id": 0,
        "text": "Sample text",
        "start_word": 0,
        "end_word": 100
    }

    with pytest.raises(ValueError):
        create_chunk_metadata(chunk, "")




def test_negative_chunk_id():
    chunk = {
        "chunk_id": -1,
        "text": "Sample text",
        "start_word": 0,
        "end_word": 100
    }

    with pytest.raises(ValueError, match="Chunk ID cannot be negative"):
        create_chunk_metadata(chunk, "doc-123")


def test_end_word_smaller_than_start_word():
    chunk = {
        "chunk_id": 0,
        "text": "Sample text",
        "start_word": 100,
        "end_word": 50
    }

    with pytest.raises(ValueError, match="End word must be greater than start word"):
        create_chunk_metadata(chunk, "doc-123")


def test_empty_chunk_text():
    chunk = {
        "chunk_id": 0,
        "text": "",
        "start_word": 0,
        "end_word": 100
    }

    with pytest.raises(ValueError, match="Chunk text cannot be empty"):
        create_chunk_metadata(chunk, "doc-123")


def test_zero_chunk_size():
    chunk = {
        "chunk_id": 0,
        "text": "Sample text",
        "start_word": 50,
        "end_word": 50
    }

    with pytest.raises(ValueError, match="End word must be greater than start word"):
        create_chunk_metadata(chunk, "doc-123")

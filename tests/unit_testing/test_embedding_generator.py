
import numpy as np
import pytest

from unittest.mock import MagicMock, patch

import src.embeddings.embedding_generator as embedding_module

from src.embeddings.embedding_generator import (
    load_embedding_model,
    generate_embedding,
    generate_embeddings,
    attach_embeddings_to_chunks
)
from src.metadata.metadata_manager import create_document_metadata, create_chunk_metadata
from src.chunking.text_chunker import fixed_size_chunking

# ==========================================
# 1. MODEL LOADING TEST
# ==========================================

def test_load_embedding_model():

    with patch.object(
        embedding_module,
        "SentenceTransformer"
    ) as mock_model:

        mock_instance = MagicMock()
        mock_model.return_value = mock_instance

        result = load_embedding_model()

        assert result is mock_instance

        mock_model.assert_called_once_with(
            "sentence-transformers/all-MiniLM-L6-v2",
            device="cpu"
        )


# ==========================================
# 2. SINGLE EMBEDDING TESTS
# ==========================================

def test_generate_embedding_success():

    mock_model = MagicMock()
    mock_model.encode.return_value = np.zeros(384)

    text = "Machine learning is part of AI."

    result = generate_embedding(mock_model, text)

    assert isinstance(result, np.ndarray)
    assert result.shape == (384,)
    assert np.isfinite(result).all()

    mock_model.encode.assert_called_once_with(
        text,
        convert_to_numpy=True
    )


def test_generate_embedding_non_string_input():

    mock_model = MagicMock()

    with pytest.raises(TypeError, match="Text must be a string"):
        generate_embedding(mock_model, 123)


def test_generate_embedding_empty_text():

    mock_model = MagicMock()

    with pytest.raises(ValueError, match="Text cannot be empty"):
        generate_embedding(mock_model, "")


def test_generate_embedding_whitespace_text():

    mock_model = MagicMock()

    with pytest.raises(ValueError, match="Text cannot be empty"):
        generate_embedding(mock_model, "   ")


def test_generate_embedding_invalid_dimensions():

    mock_model = MagicMock()
    mock_model.encode.return_value = np.zeros(128)

    with pytest.raises(ValueError, match="Unexpected embedding dimensions"):
        generate_embedding(mock_model, "Test sentence")


def test_generate_embedding_non_finite_values():

    mock_model = MagicMock()

    embedding = np.zeros(384)
    embedding[0] = np.nan

    mock_model.encode.return_value = embedding

    with pytest.raises(ValueError, match="NaN or infinity"):
        generate_embedding(mock_model, "Test sentence")


# ==========================================
# 3. BATCH EMBEDDING TESTS
# ==========================================

def test_generate_embeddings_success():

    mock_model = MagicMock()

    texts = [
        "Machine learning is part of AI.",
        "Deep learning uses neural networks.",
        "Python is a programming language."
    ]

    mock_model.encode.return_value = np.zeros((3, 384))

    result = generate_embeddings(mock_model, texts)

    assert isinstance(result, np.ndarray)
    assert result.shape == (3, 384)
    assert np.isfinite(result).all()

    mock_model.encode.assert_called_once_with(
        texts,
        convert_to_numpy=True,
        batch_size=64,
        show_progress_bar=False
    )


def test_generate_embeddings_invalid_input():

    mock_model = MagicMock()

    with pytest.raises(TypeError, match="Texts must be a list"):
        generate_embeddings(mock_model, "invalid")


def test_generate_embeddings_empty_list():

    mock_model = MagicMock()

    with pytest.raises(ValueError, match="Texts list cannot be empty"):
        generate_embeddings(mock_model, [])


def test_generate_embeddings_non_string_item():

    mock_model = MagicMock()

    texts = [
        "Valid text",
        123
    ]

    with pytest.raises(TypeError, match="Every item must be a string"):
        generate_embeddings(mock_model, texts)


def test_generate_embeddings_empty_text():

    mock_model = MagicMock()

    texts = [
        "Valid text",
        "   "
    ]

    with pytest.raises(ValueError, match="Text items cannot be empty"):
        generate_embeddings(mock_model, texts)


def test_generate_embeddings_invalid_dimensions():

    mock_model = MagicMock()

    texts = ["Text one", "Text two"]

    mock_model.encode.return_value = np.zeros((2, 128))

    with pytest.raises(ValueError, match="Unexpected embedding dimensions"):
        generate_embeddings(mock_model, texts)


def test_generate_embeddings_non_finite_values():

    mock_model = MagicMock()

    texts = ["Text one", "Text two"]

    embeddings = np.zeros((2, 384))
    embeddings[0][0] = np.nan

    mock_model.encode.return_value = embeddings

    with pytest.raises(ValueError, match="NaN or infinity"):
        generate_embeddings(mock_model, texts)


# ==========================================
# 4. CHUNK + EMBEDDING ASSOCIATION TESTS
# ==========================================

def test_attach_embeddings_to_chunks_success():

    chunks = [
        {
            "chunk_id": 0,
            "document_id": "doc-123",
            "text": "Machine learning is part of AI.",
            "start_word": 0,
            "end_word": 7
        },
        {
            "chunk_id": 1,
            "document_id": "doc-123",
            "text": "Deep learning uses neural networks.",
            "start_word": 7,
            "end_word": 12
        }
    ]

    embeddings = np.array([
        np.zeros(384),
        np.ones(384)
    ])

    result = attach_embeddings_to_chunks(chunks, embeddings)

    assert len(result) == 2

    assert np.array_equal(
        result[0]["embedding"],
        embeddings[0]
    )

    assert np.array_equal(
        result[1]["embedding"],
        embeddings[1]
    )

    assert result[0]["chunk_id"] == 0
    assert result[1]["chunk_id"] == 1

    assert result[0]["document_id"] == "doc-123"
    assert result[1]["document_id"] == "doc-123"

    assert result[0]["start_word"] == 0
    assert result[1]["end_word"] == 12

    assert "embedding" not in chunks[0]
    assert "embedding" not in chunks[1]


def test_chunks_must_be_list():

    embeddings = np.zeros((1, 384))

    with pytest.raises(TypeError, match="Chunks must be a list"):
        attach_embeddings_to_chunks("invalid", embeddings)


def test_embeddings_must_be_numpy_array():

    chunks = [
        {"chunk_id": 0, "document_id": "doc-123"}
    ]

    with pytest.raises(TypeError, match="Embeddings must be a NumPy array"):
        attach_embeddings_to_chunks(chunks, [[0.1] * 384])


def test_empty_chunks_list():

    embeddings = np.zeros((0, 384))

    with pytest.raises(ValueError, match="Chunks list cannot be empty"):
        attach_embeddings_to_chunks([], embeddings)


def test_chunks_embeddings_count_mismatch():

    chunks = [
        {"chunk_id": 0, "document_id": "doc-123"},
        {"chunk_id": 1, "document_id": "doc-123"}
    ]

    embeddings = np.zeros((1, 384))

    with pytest.raises(ValueError, match="count must match"):
        attach_embeddings_to_chunks(chunks, embeddings)


def test_invalid_embedding_dimensions():

    chunks = [
        {"chunk_id": 0, "document_id": "doc-123"}
    ]

    embeddings = np.zeros((1, 128))

    with pytest.raises(ValueError, match="Unexpected embedding dimensions"):
        attach_embeddings_to_chunks(chunks, embeddings)


def test_embedding_contains_nan():

    chunks = [
        {"chunk_id": 0, "document_id": "doc-123"}
    ]

    embeddings = np.zeros((1, 384))
    embeddings[0][0] = np.nan

    with pytest.raises(ValueError, match="NaN or infinity"):
        attach_embeddings_to_chunks(chunks, embeddings)


def test_missing_chunk_id():

    chunks = [
        {"document_id": "doc-123"}
    ]

    embeddings = np.zeros((1, 384))

    with pytest.raises(ValueError, match="Missing chunk_id"):
        attach_embeddings_to_chunks(chunks, embeddings)


def test_missing_document_id():

    chunks = [
        {"chunk_id": 0}
    ]

    embeddings = np.zeros((1, 384))

    with pytest.raises(ValueError, match="Missing document_id"):
        attach_embeddings_to_chunks(chunks, embeddings)


def test_invalid_chunk_id():

    chunks = [
        {"chunk_id": -1, "document_id": "doc-123"}
    ]

    embeddings = np.zeros((1, 384))

    with pytest.raises(ValueError, match="Invalid chunk_id"):
        attach_embeddings_to_chunks(chunks, embeddings)


def test_empty_document_id():

    chunks = [
        {"chunk_id": 0, "document_id": "   "}
    ]

    embeddings = np.zeros((1, 384))

    with pytest.raises(ValueError, match="Invalid document_id"):
        attach_embeddings_to_chunks(chunks, embeddings)


def test_chunk_metadata_with_embeddings_integration():

    # Step 1: Sample document
    document_text = """
    Machine learning is a branch of artificial intelligence.
    Deep learning uses neural networks to learn complex patterns.
    Natural language processing helps computers understand human language.
    Embeddings represent text as numerical vectors.
    """

    # Step 2: Generate chunks
    chunks = fixed_size_chunking(
        text=document_text,
        chunk_size=10,
        overlap=2
    )

    assert len(chunks) > 0

    # Step 3: Create document metadata
    file_record = {
        "file_name": "sample.txt",
        "file_path": "data/sample.txt",
        "extension": ".txt",
        "file_size": len(document_text.encode("utf-8"))
    }

    document_metadata = create_document_metadata(
        file_record=file_record,
        total_chunks=len(chunks)
    )

    document_id = document_metadata["document_id"]

    # Step 4: Create chunk metadata
    chunk_metadata_records = [
        create_chunk_metadata(chunk, document_id)
        for chunk in chunks
    ]

    # Step 5: Combine original chunks with metadata
    chunks_with_metadata = [
        {**chunk, **metadata}
        for chunk, metadata in zip(chunks, chunk_metadata_records)
    ]

    original_chunks = [chunk.copy() for chunk in chunks_with_metadata]

    # Step 6: Load actual embedding model
    model = load_embedding_model()

    # Step 7: Generate embeddings
    texts = [
        chunk["text"]
        for chunk in chunks_with_metadata
    ]

    embeddings = generate_embeddings(
        model=model,
        texts=texts
    )

    # Step 8: Attach embeddings to chunks
    enriched_chunks = attach_embeddings_to_chunks(
        chunks=chunks_with_metadata,
        embeddings=embeddings
    )

    # Step 9: Verify integration results

    assert len(enriched_chunks) == len(chunks)

    assert embeddings.shape == (len(chunks), 384)

    for index, enriched_chunk in enumerate(enriched_chunks):

        assert enriched_chunk["chunk_id"] == chunks[index]["chunk_id"]

        assert enriched_chunk["document_id"] == document_id

        assert len(enriched_chunk["embedding"]) == 384

        assert np.isfinite(enriched_chunk["embedding"]).all()

    # Verify original input was not modified
    assert chunks_with_metadata == original_chunks

    assert all(
        "embedding" not in chunk
        for chunk in chunks_with_metadata
    )



def test_generate_embeddings_custom_batch_size():

    model = MagicMock()

    model.encode.return_value = np.zeros((4, 384))

    texts = ["Text one", "Text two", "Text three", "Text four"]

    result = generate_embeddings(
        model=model,
        texts=texts,
        batch_size=8
    )

    assert result.shape == (4, 384)

    model.encode.assert_called_once_with(
        texts,
        convert_to_numpy=True,
        batch_size=8,
        show_progress_bar=False
    )


def test_generate_embeddings_invalid_batch_size():

    model = MagicMock()

    texts = ["Text one", "Text two"]

    with pytest.raises(ValueError, match="Batch size must be a positive integer"):

        generate_embeddings(
            model=model,
            texts=texts,
            batch_size=0
        )


def test_generate_embeddings_negative_batch_size():

    model = MagicMock()

    texts = ["Text one", "Text two"]

    with pytest.raises(ValueError, match="Batch size must be a positive integer"):

        generate_embeddings(
            model=model,
            texts=texts,
            batch_size=-1
        )

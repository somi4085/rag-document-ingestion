
import pytest
import numpy as np
import chromadb
from chromadb.config import Settings
from src.vector_store.chroma_store import create_chroma_collection, replace_document_chunks

def test_create_chroma_collection():
    client = chromadb.EphemeralClient()

    collection = create_chroma_collection(client)

    assert collection is not None
    assert collection.name == "rag_documents"


def test_get_existing_chroma_collection():
    client = chromadb.EphemeralClient()

    first_collection = create_chroma_collection(client)
    second_collection = create_chroma_collection(client)

    assert first_collection.name == second_collection.name
    assert first_collection.id == second_collection.id
    assert client.count_collections() == 1

import numpy as np
import chromadb

from src.vector_store.chroma_store import (
    create_chroma_collection,
    store_chunks
)


def create_sample_chunks():
    """Create sample chunks with 384-dimensional embeddings."""

    return [
        {
            "chunk_id": 0,
            "document_id": "doc_001",
            "text": "Artificial intelligence enables machines to learn.",
            "start_word": 0,
            "end_word": 7,
            "chunk_size": 7,
            "embedding": np.random.rand(384).astype(np.float32)
        },
        {
            "chunk_id": 1,
            "document_id": "doc_001",
            "text": "Machine learning is a part of artificial intelligence.",
            "start_word": 7,
            "end_word": 16,
            "chunk_size": 9,
            "embedding": np.random.rand(384).astype(np.float32)
        }
    ]

def create_test_collection(tmp_path):
    client = chromadb.PersistentClient(
        path=str(tmp_path)
    )

    collection = create_chroma_collection(client)

    return collection


def test_store_single_chunk(tmp_path):
    collection = create_test_collection(tmp_path)
    chunks = create_sample_chunks()[:1]

    result = store_chunks(collection, chunks)

    assert result == 1
    assert collection.count() == 1


def test_store_multiple_chunks(tmp_path):
    collection = create_test_collection(tmp_path)
    chunks = create_sample_chunks()

    result = store_chunks(collection, chunks)

    assert result == 2
    assert collection.count() == 2


def test_stored_chunk_text_and_metadata(tmp_path):
    collection = create_test_collection(tmp_path)
    chunks = create_sample_chunks()

    store_chunks(collection, chunks)

    stored_data = collection.get(
        ids=["doc_001_0"],
        include=["documents", "metadatas"]
    )

    assert stored_data["documents"][0] == chunks[0]["text"]

    metadata = stored_data["metadatas"][0]

    assert metadata["document_id"] == "doc_001"
    assert metadata["chunk_id"] == 0
    assert metadata["start_word"] == 0
    assert metadata["end_word"] == 7
    assert metadata["chunk_size"] == 7


def test_stored_embedding(tmp_path):
    collection = create_test_collection(tmp_path)
    chunks = create_sample_chunks()

    store_chunks(collection, chunks)

    stored_data = collection.get(
        ids=["doc_001_0"],
        include=["embeddings"]
    )

    stored_embedding = stored_data["embeddings"][0]

    assert stored_embedding.shape == (384,)
    assert np.isfinite(stored_embedding).all()

    np.testing.assert_allclose(
        stored_embedding,
        chunks[0]["embedding"],
        rtol=1e-5,
        atol=1e-5
    )


def test_store_empty_chunks(tmp_path):
    collection = create_test_collection(tmp_path)

    result = store_chunks(collection, [])

    assert result == 0
    assert collection.count() == 0


def test_upsert_existing_chunk(tmp_path):
    collection = create_test_collection(tmp_path)
    chunks = create_sample_chunks()[:1]

    store_chunks(collection, chunks)

    updated_chunk = chunks[0].copy()
    updated_chunk["text"] = "Updated artificial intelligence text."
    updated_chunk["embedding"] = np.ones(384, dtype=np.float32)

    result = store_chunks(collection, [updated_chunk])

    stored_data = collection.get(
        ids=["doc_001_0"],
        include=["documents", "embeddings"]
    )

    assert result == 1
    assert collection.count() == 1
    assert stored_data["documents"][0] == updated_chunk["text"]

    np.testing.assert_allclose(
        stored_data["embeddings"][0],
        updated_chunk["embedding"],
        rtol=1e-5,
        atol=1e-5
    )




def test_store_chunks_invalid_input_type(tmp_path):
    collection = create_test_collection(tmp_path)

    with pytest.raises(TypeError):
        store_chunks(collection, None)


def test_store_chunks_invalid_item_type(tmp_path):
    collection = create_test_collection(tmp_path)

    with pytest.raises(TypeError):
        store_chunks(collection, ["invalid chunk"])


def test_store_chunks_missing_required_field(tmp_path):
    collection = create_test_collection(tmp_path)

    chunks = create_sample_chunks()
    del chunks[0]["embedding"]

    with pytest.raises(ValueError):
        store_chunks(collection, chunks)


def test_store_chunks_negative_chunk_id(tmp_path):
    collection = create_test_collection(tmp_path)

    chunks = create_sample_chunks()
    chunks[0]["chunk_id"] = -1

    with pytest.raises(ValueError):
        store_chunks(collection, chunks)


def test_store_chunks_empty_document_id(tmp_path):
    collection = create_test_collection(tmp_path)

    chunks = create_sample_chunks()
    chunks[0]["document_id"] = ""

    with pytest.raises(ValueError):
        store_chunks(collection, chunks)


def test_store_chunks_invalid_chunk_size(tmp_path):
    collection = create_test_collection(tmp_path)

    chunks = create_sample_chunks()
    chunks[0]["chunk_size"] = 100

    with pytest.raises(ValueError):
        store_chunks(collection, chunks)


def test_store_chunks_invalid_embedding_dimension(tmp_path):
    collection = create_test_collection(tmp_path)

    chunks = create_sample_chunks()
    chunks[0]["embedding"] = np.random.rand(128).astype(np.float32)

    with pytest.raises(ValueError):
        store_chunks(collection, chunks)


def test_store_chunks_non_finite_embedding(tmp_path):
    collection = create_test_collection(tmp_path)

    chunks = create_sample_chunks()
    chunks[0]["embedding"] = np.full(384, np.nan, dtype=np.float32)

    with pytest.raises(ValueError):
        store_chunks(collection, chunks)


def test_replace_document_with_fewer_chunks(tmp_path):
    collection = create_test_collection(tmp_path)

    old_chunks = create_sample_chunks()
    store_chunks(collection, old_chunks)

    new_chunks = [dict(old_chunks[0])]
    new_chunks[0]["text"] = "Updated document content"

    result = replace_document_chunks(
        collection,
        "doc_001",
        new_chunks
    )

    assert result["inserted_count"] == 1
    assert result["deleted_count"] == 1

    records = collection.get(
        where={"document_id": "doc_001"},
        include=["documents"]
    )

    assert len(records["ids"]) == 1
    assert records["documents"][0] == "Updated document content"


def test_replace_document_with_same_number_of_chunks(tmp_path):
    collection = create_test_collection(tmp_path)

    old_chunks = create_sample_chunks()
    store_chunks(collection, old_chunks)

    new_chunks = [dict(chunk) for chunk in old_chunks]
    new_chunks[0]["text"] = "Updated first chunk"

    result = replace_document_chunks(
        collection,
        "doc_001",
        new_chunks
    )

    assert result["inserted_count"] == 2
    assert result["deleted_count"] == 0

    records = collection.get(
        where={"document_id": "doc_001"},
        include=["documents"]
    )

    assert len(records["ids"]) == 2
    assert "Updated first chunk" in records["documents"]


def test_replace_document_with_empty_chunks(tmp_path):
    collection = create_test_collection(tmp_path)

    old_chunks = create_sample_chunks()
    store_chunks(collection, old_chunks)

    result = replace_document_chunks(
        collection,
        "doc_001",
        []
    )

    assert result["inserted_count"] == 0
    assert result["deleted_count"] == 2

    records = collection.get(
        where={"document_id": "doc_001"},
        include=[]
    )

    assert len(records["ids"]) == 0


def test_replace_rejects_different_document_id(tmp_path):
    collection = create_test_collection(tmp_path)

    chunks = create_sample_chunks()
    chunks[0]["document_id"] = "doc_002"

    with pytest.raises(ValueError):
        replace_document_chunks(
            collection,
            "doc_001",
            chunks
        )


from pathlib import Path

import chromadb
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VECTOR_STORE_PATH = PROJECT_ROOT / "data" / "vector_store"

def create_chroma_client():
    """
    Initialize and return a persistent ChromaDB client.
    """

    VECTOR_STORE_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(VECTOR_STORE_PATH)
    )

    return client

def create_chroma_collection(client):
    """
    Get an existing ChromaDB collection or create a new one.
    """

    collection = client.get_or_create_collection(
        name="rag_documents",
        metadata={
            "hnsw:space": "cosine"
        }
    )

    return collection

def store_chunks(collection, chunks):
    """
    Store chunk text, embeddings, and metadata in ChromaDB.
    Uses upsert to insert new records or update existing records.
    """

    if not isinstance(chunks, list):
        raise TypeError("Chunks must be a list")

    if not chunks:
        return 0

    ids = []
    documents = []
    embeddings = []
    metadatas = []

    seen_ids = set()

    for chunk in chunks:

        if not isinstance(chunk, dict):
            raise TypeError("Each chunk must be a dictionary")

        required_fields = [
            "chunk_id",
            "document_id",
            "text",
            "start_word",
            "end_word",
            "chunk_size",
            "embedding"
        ]

        for field in required_fields:
            if field not in chunk:
                raise ValueError(f"Missing required field: {field}")

        chunk_id = chunk["chunk_id"]
        document_id = chunk["document_id"]
        text = chunk["text"]

        if type(chunk_id) is not int or chunk_id < 0:
            raise ValueError("chunk_id must be a non-negative integer")

        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id must be a non-empty string")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Chunk text cannot be empty")

        start_word = chunk["start_word"]
        end_word = chunk["end_word"]
        chunk_size = chunk["chunk_size"]

        for field_name, value in [
            ("start_word", start_word),
            ("end_word", end_word),
            ("chunk_size", chunk_size)
        ]:
            if type(value) is not int or value < 0:
                raise ValueError(
                    f"{field_name} must be a non-negative integer"
                )

        if end_word <= start_word:
            raise ValueError("end_word must be greater than start_word")

        if chunk_size != end_word - start_word:
            raise ValueError("chunk_size does not match word positions")

        embedding = np.asarray(
            chunk["embedding"],
            dtype=np.float32
        )

        if embedding.shape != (384,):
            raise ValueError(
                "Embedding must contain exactly 384 dimensions"
            )

        if not np.isfinite(embedding).all():
            raise ValueError("Embedding contains non-finite values")

        record_id = f"{document_id}_{chunk_id}"

        if record_id in seen_ids:
            raise ValueError(f"Duplicate chunk ID: {record_id}")

        seen_ids.add(record_id)

        ids.append(record_id)
        documents.append(text)
        embeddings.append(embedding.tolist())

        metadatas.append({
            "document_id": document_id,
            "chunk_id": chunk_id,
            "start_word": start_word,
            "end_word": end_word,
            "chunk_size": chunk_size
        })

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return len(ids)

def replace_document_chunks(collection, document_id, chunks):
    """
    Replace all stored chunks belonging to a document.

    New chunks are inserted or updated.
    Old chunks that are no longer present are deleted.

    Passing an empty list intentionally deletes all chunks
    belonging to the specified document.
    """

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("Document ID must be a non-empty string")

    if not isinstance(chunks, list):
        raise TypeError("Chunks must be a list")

    for chunk in chunks:

        if not isinstance(chunk, dict):
            raise TypeError("Each chunk must be a dictionary")

        if chunk.get("document_id") != document_id:
            raise ValueError(
                "All chunks must belong to the same document"
            )

    # Insert or update the new chunks.
    inserted_count = store_chunks(
        collection,
        chunks
    )

    # Generate the expected IDs for the new chunks.
    expected_ids = {
        f"{document_id}_{chunk['chunk_id']}"
        for chunk in chunks
    }

    # Retrieve all currently stored chunks for this document.
    existing_records = collection.get(
        where={
            "document_id": document_id
        },
        include=[]
    )

    existing_ids = set(existing_records["ids"])

    # Identify chunks that are no longer required.
    stale_ids = list(existing_ids - expected_ids)

    # Delete outdated chunks.
    if stale_ids:
        collection.delete(
            ids=stale_ids
        )

    return {
        "inserted_count": inserted_count,
        "deleted_count": len(stale_ids)
    }
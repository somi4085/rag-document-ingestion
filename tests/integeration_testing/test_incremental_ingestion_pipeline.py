
import chromadb
import numpy as np

from src.chunking.text_chunker import fixed_size_chunking
from src.ingestion.incremental_ingestion import (
    ingest_document_incrementally,
    delete_document_incrementally
)
from src.ingestion.document_registry import load_document_registry
from src.vector_store.chroma_store import create_chroma_collection


def create_integration_chunk_builder():

    def chunk_builder(text, document_id):

        raw_chunks = fixed_size_chunking(
            text=text,
            chunk_size=3,
            overlap=0
        )

        chunks = []

        for chunk in raw_chunks:

            chunks.append({
                **chunk,
                "document_id": document_id,
                "chunk_size": chunk["end_word"] - chunk["start_word"],
                "embedding": np.ones(384, dtype=np.float32)
            })

        return chunks

    return chunk_builder


def test_incremental_ingestion_complete_lifecycle(tmp_path):

    client = chromadb.PersistentClient(
        path=str(tmp_path / "vector_store")
    )

    collection = create_chroma_collection(client)

    document_path = tmp_path / "company_policy.txt"
    registry_path = tmp_path / "document_registry.json"

    chunk_builder = create_integration_chunk_builder()

    
    original_text = (
        "Company policies define employee responsibilities "
        "and workplace safety requirements"
    )

    first_result = ingest_document_incrementally(
        collection,
        document_path,
        original_text,
        chunk_builder,
        registry_path
    )

    assert first_result["status"] == "new"

    document_id = first_result["document_id"]

    first_records = collection.get(
        where={"document_id": document_id},
        include=["documents"]
    )

    assert len(first_records["ids"]) == 3

 
    second_result = ingest_document_incrementally(
        collection,
        document_path,
        original_text,
        chunk_builder,
        registry_path
    )

    assert second_result["status"] == "unchanged"
    assert second_result["document_id"] == document_id

    unchanged_records = collection.get(
        where={"document_id": document_id},
        include=[]
    )

    assert len(unchanged_records["ids"]) == 3

    
    modified_text = "Updated company policies define employee responsibilities"

    third_result = ingest_document_incrementally(
        collection,
        document_path,
        modified_text,
        chunk_builder,
        registry_path
    )

    
    assert third_result["status"] == "modified"
    assert third_result["document_id"] == document_id
    assert third_result["inserted_count"] == 2
    assert third_result["deleted_count"] == 1

    updated_records = collection.get(
        where={"document_id": document_id},
        include=["documents"]
    )

    assert len(updated_records["ids"]) == 2

    assert set(updated_records["documents"]) == {
        "Updated company policies",
        "define employee responsibilities"
    }


    
    deletion_result = delete_document_incrementally(
        collection,
        document_path,
        registry_path
    )

    assert deletion_result["status"] == "deleted"
    assert deletion_result["deleted_count"] == 2

    final_records = collection.get(include=[])

    assert len(final_records["ids"]) == 0

    final_registry = load_document_registry(registry_path)

    assert final_registry["documents"] == {}

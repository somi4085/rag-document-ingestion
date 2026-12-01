from uuid import uuid4
from datetime import datetime, timezone

def create_document_metadata(file_record: dict, total_chunks: int, ingestion_status: str="success") -> dict:
    if not isinstance(file_record, dict):
        raise TypeError("File record must be a dictionary")

    required_fields = [
        "file_name",
        "file_path",
        "extension",
        "file_size"
    ]

    for field in required_fields:
        if field not in file_record:
            raise ValueError(f"Missing required filed : {field}")

        if total_chunks < 0:
            raise ValueError("Total chunks cannot be a negative")

        document_metadata = {
            "document_id": str(uuid4()),
            "file_name": file_record["file_name"],
            "file_path": file_record["file_path"],
            "file_type": file_record["extension"].lstrip(".").lower(),
            "file_size": file_record["file_size"],
            "total_chunks": total_chunks,
            "ingestion_status": ingestion_status,
            "created_at": datetime.now(timezone.utc).isoformat()
        }

        return document_metadata




def create_chunk_metadata(
    chunk: dict,
    document_id: str
) -> dict:

    if not isinstance(chunk, dict):
        raise TypeError("Chunk must be a dictionary")

    if not isinstance(document_id, str):
        raise TypeError("Document ID must be a string")

    if not document_id.strip():
        raise ValueError("Document ID cannot be empty")

    required_fields = [
        "chunk_id",
        "text",
        "start_word",
        "end_word"
    ]

    for field in required_fields:
        if field not in chunk:
            raise ValueError(f"Missing required chunk field: {field}")

    chunk_id = chunk["chunk_id"]
    text = chunk["text"]
    start_word = chunk["start_word"]
    end_word = chunk["end_word"]

   
    if type(chunk_id) is not int:
        raise TypeError("Chunk ID must be an integer")

    if chunk_id < 0:
        raise ValueError("Chunk ID cannot be negative")

    
    if not isinstance(text, str):
        raise TypeError("Chunk text must be a string")

    if not text.strip():
        raise ValueError("Chunk text cannot be empty")

    
    if type(start_word) is not int or type(end_word) is not int:
        raise TypeError("Word positions must be integers")

    if start_word < 0 or end_word < 0:
        raise ValueError("Word positions cannot be negative")

    if end_word <= start_word:
        raise ValueError("End word must be greater than start word")

    chunk_metadata = {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "start_word": start_word,
        "end_word": end_word,
        "chunk_size": end_word - start_word
    }

    return chunk_metadata



    
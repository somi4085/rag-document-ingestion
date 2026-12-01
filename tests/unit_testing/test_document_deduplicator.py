import pytest
import tracemalloc
from src.deduplication.document_deduplicator import generate_content_hash, is_duplicate, process_document_batch
from src.deduplication.document_deduplicator import (
    generate_content_hash,
    is_duplicate,
    process_document_batch,
    process_documents_in_batches
)
def test_generate_content_hash():
    result = generate_content_hash("Hello world")

    assert isinstance(result, str)
    assert len(result) == 64

    #test_same_content_generates_same_hash
    assert generate_content_hash("Hello World") == generate_content_hash("Hello World")

    #test_different_content_generates_different_hash
    assert generate_content_hash("hello world") != generate_content_hash("Hello world")

    #test_empty_content_generates_valid_hash
    result1 = generate_content_hash("")
    assert isinstance(result1, str)
    assert len(result1) == 64

    # test_unicode_content_hash
    result2 = generate_content_hash("नमस्ते café 日本語")
    assert isinstance(result2, str)
    assert len(result2) == 64

    #test_invalid_content_type
    with pytest.raises(TypeError):
        generate_content_hash(123)

def test_existing_hash_is_duplicate():
    existing_hashes = {"hash_abc", "hash_xyz"}

    result = is_duplicate("hash_abc", existing_hashes)

    assert result is True

    #test_new_hash_is_not_duplicate
    assert is_duplicate("hash_new", existing_hashes) is False

    # test_empty_hash_set
    existing_hashes1 = set()
    assert is_duplicate("hash_abc", existing_hashes1) is False


def test_batch_with_multiple_documents():
    documents = [
        {"file_path": "a.txt", "text": "Hello"},
        {"file_path": "b.txt", "text": "Python"}
    ]

    result = process_document_batch(documents, set())

    assert len(result["unique_documents"]) == 2
    assert len(result["duplicate_documents"]) == 0

    # test_batch_with_duplicate_documents

    documents1 = [
            {"file_path": "a.txt", "text": "Hello"},
            {"file_path": "b.txt", "text": "Hello"}
        ]
    result3 = process_document_batch(documents1, set())

    assert len(result3["unique_documents"]) == 1
    assert len(result3["duplicate_documents"]) == 1

    # test_batch_with_existing_hashes
    existing_hash = generate_content_hash("Hello")
    documents2 = [
            {"file_path": "a.txt", "text": "Hello"},
            {"file_path": "b.txt", "text": "Python"}
    ]
    result1 = process_document_batch(documents2, {existing_hash})

    assert len(result1["unique_documents"]) == 1
    assert len(result1["duplicate_documents"]) == 1

    # test_batch_empty_input
    result2 = process_document_batch([],set())

    assert result2["unique_documents"] == []
    assert result2["duplicate_documents"] == []

def test_batch_preserves_document_metadata():
    documents = [
        {
            "file_path": "a.txt",
            "text": "Hello",
            "file_type": "txt"
        }
    ]

    result = process_document_batch(documents, set())

    unique_document = result["unique_documents"][0]

    assert unique_document["file_path"] == "a.txt"
    assert unique_document["file_type"] == "txt"
    assert unique_document["content_hash"] == generate_content_hash("Hello")


def test_batch_does_not_modify_existing_hashes():
    existing_hash = generate_content_hash("Existing")
    existing_hashes = {existing_hash}

    documents = [
        {"file_path": "a.txt", "text": "New content"}
    ]

    process_document_batch(documents, existing_hashes)

    assert existing_hashes == {existing_hash}


def test_batch_detects_duplicate_within_same_batch():
    documents = [
        {"file_path": "a.txt", "text": "Hello"},
        {"file_path": "b.txt", "text": "Python"},
        {"file_path": "c.txt", "text": "Hello"}
    ]

    result = process_document_batch(documents, set())

    assert len(result["unique_documents"]) == 2
    assert len(result["duplicate_documents"]) == 1
    assert result["duplicate_documents"][0]["file_path"] == "c.txt"


def test_batch_handles_missing_text_field():
    documents = [
        {"file_path": "a.txt"},
        {"file_path": "b.txt", "text": "Python"}
    ]

    result = process_document_batch(documents, set())

    assert len(result["unique_documents"]) == 1
    assert len(result["invalid_documents"]) == 1
    assert "missing the 'text' field" in result["invalid_documents"][0]["error"]


def test_batch_handles_none_text():
    documents = [
        {"file_path": "a.txt", "text": None},
        {"file_path": "b.txt", "text": "Python"}
    ]

    result = process_document_batch(documents, set())

    assert len(result["unique_documents"]) == 1
    assert len(result["invalid_documents"]) == 1
    assert "must be a string" in result["invalid_documents"][0]["error"]


def test_batch_handles_integer_text():
    documents = [
        {"file_path": "a.txt", "text": 123},
        {"file_path": "b.txt", "text": "Python"}
    ]

    result = process_document_batch(documents, set())

    assert len(result["unique_documents"]) == 1
    assert len(result["invalid_documents"]) == 1


def test_batch_handles_non_dictionary_document():
    documents = [
        "Hello World",
        {"file_path": "b.txt", "text": "Python"}
    ]

    result = process_document_batch(documents, set())

    assert len(result["unique_documents"]) == 1
    assert len(result["invalid_documents"]) == 1
    assert "must be a dictionary" in result["invalid_documents"][0]["error"]


def test_batch_preserves_invalid_document_and_error():
    invalid_document = {"file_path": "a.txt", "text": None}

    result = process_document_batch([invalid_document], set())

    invalid_record = result["invalid_documents"][0]

    assert invalid_record["document"] == invalid_document
    assert isinstance(invalid_record["error"], str)
    assert invalid_record["error"]


def test_batch_continues_after_multiple_invalid_documents():
    documents = [
        {"file_path": "a.txt", "text": None},
        {"file_path": "b.txt"},
        {"file_path": "c.txt", "text": "Python"},
        {"file_path": "d.txt", "text": "Python"}
    ]

    result = process_document_batch(documents, set())

    assert len(result["unique_documents"]) == 1
    assert len(result["duplicate_documents"]) == 1
    assert len(result["invalid_documents"]) == 2



from src.deduplication.document_deduplicator import (
    process_documents_in_batches
)


def test_process_documents_in_multiple_batches():
    documents = [
        {"file_path": f"doc_{index}.txt", "text": f"Content {index}"}
        for index in range(5)
    ]

    results = list(
        process_documents_in_batches(
            documents,
            existing_hashes=set(),
            batch_size=2
        )
    )

    assert len(results) == 3

    assert len(results[0]["unique_documents"]) == 2
    assert len(results[1]["unique_documents"]) == 2
    assert len(results[2]["unique_documents"]) == 1

    total_processed = sum(
        len(batch["unique_documents"]) +
        len(batch["duplicate_documents"]) +
        len(batch["invalid_documents"])
        for batch in results
    )

    assert total_processed == 5



def test_detects_duplicates_across_batches():
    documents = [
        {"file_path": "a.txt", "text": "Hello"},
        {"file_path": "b.txt", "text": "Python"},
        {"file_path": "c.txt", "text": "Hello"},
    ]

    results = list(
        process_documents_in_batches(
            documents,
            existing_hashes=set(),
            batch_size=2
        )
    )

    assert len(results) == 2

    # First batch: two unique documents
    assert len(results[0]["unique_documents"]) == 2
    assert len(results[0]["duplicate_documents"]) == 0

    # Second batch: Hello was already processed
    assert len(results[1]["unique_documents"]) == 0
    assert len(results[1]["duplicate_documents"]) == 1

    assert (
        results[1]["duplicate_documents"][0]["file_path"]
        == "c.txt"
    )



def test_batch_processing_consumes_documents_lazily():
    consumed_documents = []

    def document_generator():
        for index in range(5):
            consumed_documents.append(index)

            yield {
                "file_path": f"doc_{index}.txt",
                "text": f"Content {index}"
            }

    results = process_documents_in_batches(
        document_generator(),
        existing_hashes=set(),
        batch_size=2
    )

    # Generator should not consume documents immediately
    assert consumed_documents == []

    # First next() should consume only two documents
    first_batch = next(results)

    assert consumed_documents == [0, 1]
    assert len(first_batch["unique_documents"]) == 2

    # Second next() should consume only two more
    second_batch = next(results)

    assert consumed_documents == [0, 1, 2, 3]
    assert len(second_batch["unique_documents"]) == 2


def generate_documents(document_count):
    for index in range(document_count):
        content = f"This is document content number {index // 2}"

        yield {
            "file_path": f"document_{index}.txt",
            "text": content
        }

def run_original_deduplication(document_count):
    documents = list(generate_documents(document_count))

    result = process_document_batch(
        documents,
        existing_hashes=set()
    )

    return {
        "unique_count": len(result["unique_documents"]),
        "duplicate_count": len(result["duplicate_documents"]),
        "invalid_count": len(result["invalid_documents"])
    }

def run_batched_deduplication(document_count, batch_size):
    documents = generate_documents(document_count)

    unique_count = 0
    duplicate_count = 0
    invalid_count = 0

    for batch_result in process_documents_in_batches(
        documents,
        existing_hashes=set(),
        batch_size=batch_size
    ):
        unique_count += len(batch_result["unique_documents"])
        duplicate_count += len(batch_result["duplicate_documents"])
        invalid_count += len(batch_result["invalid_documents"])

        # Batch result ko retain nahi kar rahe.
        del batch_result

    return {
        "unique_count": unique_count,
        "duplicate_count": duplicate_count,
        "invalid_count": invalid_count
    }


def test_batch_processing_continues_after_invalid_document():
    documents = [
        {"text": "Document A"},
        {"file_path": "missing_text.txt"},
        {"text": "Document B"}
    ]

    result = list(
        process_documents_in_batches(
            documents,
            existing_hashes = set(),
            batch_size=3
        )
    )

    assert len(result) == 1 
    assert len(result[0]["unique_documents"]) == 2
    assert len(result[0]["invalid_documents"]) == 1

def test_duplicate_detection_across_batches():
    documents = [
        {"text": "Document A"},
        {"text": "Document B"},
        {"text": "Document A"},
        {"text": "Document C"}
    ]

    results = list(
        process_documents_in_batches(
            documents,
            existing_hashes=set(),
            batch_size=2
        )
    )

    assert len(results) == 2

    assert len(results[0]["unique_documents"]) == 2
    assert len(results[1]["unique_documents"]) == 1
    assert len(results[1]["duplicate_documents"]) == 1





def test_existing_hashes_not_modified():

    existing_hashes = {
        generate_content_hash("Existing document")
    }

    original_hashes = existing_hashes.copy()

    documents = [
        {"text": "Existing document"},
        {"text": "New document"}
    ]

    list(
        process_documents_in_batches(
            documents,
            existing_hashes=existing_hashes,
            batch_size=1
        )
    )

    assert existing_hashes == original_hashes
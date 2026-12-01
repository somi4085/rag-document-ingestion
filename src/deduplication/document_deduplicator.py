import hashlib

def generate_content_hash(content: str) -> str:
    if not isinstance(content, str):
        raise TypeError("Content must be a string")

    content_bytes = content.encode("utf-8")

    content_hash = hashlib.sha256(content_bytes).hexdigest()

    return content_hash


def is_duplicate(content_hash: str, existing_hashes: set) -> bool:
    return content_hash in existing_hashes


def process_document_batch(documents: list[dict], existing_hashes: set) -> dict:
    unique_documents = []
    duplicate_documents = []

    known_hashes = set(existing_hashes)

    for document in documents:
        content = document["text"]

        content_hash = generate_content_hash(content)

        document_record = {
            **document,
            "content_hash": content_hash
        }

        if is_duplicate(content_hash, known_hashes):
            duplicate_documents.append(document_record)

        else:
            unique_documents.append(document_record)

            known_hashes.add(content_hash)

    return {    
        "unique_documents": unique_documents,
        "duplicate_documents": duplicate_documents
    }



def _process_document_batch(
    documents: list[dict],
    known_hashes: set
) -> dict:

    unique_documents = []
    duplicate_documents = []
    invalid_documents = []

    for document in documents:
        try:
            # Validate document structure
            if not isinstance(document, dict):
                raise TypeError("Document must be a dictionary")

            if "text" not in document:
                raise ValueError("Document is missing the 'text' field")

            content = document["text"]

            if not isinstance(content, str):
                raise TypeError("Document text must be a string")

            # Generate content hash
            content_hash = generate_content_hash(content)

            document_record = {
                **document,
                "content_hash": content_hash
            }

            # Check whether document is a duplicate
            if is_duplicate(content_hash, known_hashes):
                duplicate_documents.append(document_record)

            else:
                unique_documents.append(document_record)

                # Update the shared hash set directly
                known_hashes.add(content_hash)

        except (TypeError, ValueError, KeyError) as error:
            invalid_documents.append({
                "document": document,
                "error": str(error)
            })

    return {
        "unique_documents": unique_documents,
        "duplicate_documents": duplicate_documents,
        "invalid_documents": invalid_documents
    }


def process_document_batch(
    documents: list[dict],
    existing_hashes: set
) -> dict:

    # Copy caller's hash set to prevent external mutation
    known_hashes = set(existing_hashes)

    return _process_document_batch(
        documents,
        known_hashes
    )


def process_documents_in_batches(
    documents,
    existing_hashes: set,
    batch_size: int
):

    if batch_size <= 0:
        raise ValueError("Batch size must be greater than zero")

    # Create one copy for the complete batch-processing operation
    known_hashes = set(existing_hashes)

    current_batch = []

    for document in documents:
        current_batch.append(document)

        if len(current_batch) == batch_size:

            result = _process_document_batch(
                current_batch,
                known_hashes
            )

            yield result

            current_batch = []

    # Process remaining documents
    if current_batch:

        result = _process_document_batch(
            current_batch,
            known_hashes
        )

        yield result

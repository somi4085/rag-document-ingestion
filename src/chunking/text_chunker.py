from collections.abc import Iterator
from transformers import AutoTokenizer

def fixed_size_chunking(
    text: str,
    chunk_size: int,
    overlap: int
) -> list[dict]:

    if not isinstance(text, str):
        raise TypeError("Text must be a string")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero")

    if overlap < 0:
          raise ValueError("Overlap cannot be negative")

    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")

    if not text.strip():
        return []

    words = text.split()

    chunks = []
    step_size = chunk_size - overlap

    start = 0
    chunk_id = 0

    while start < len(words):

        end = min(start + chunk_size, len(words))

        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)

        chunk_record = {
            "chunk_id": chunk_id,
            "text": chunk_text,
            "start_word": start,
            "end_word": end
        }

        chunks.append(chunk_record)

        if end == len(words):
            break

        start += step_size
        chunk_id += 1

    return chunks

def fixed_size_generator_chunk(text: str, chunk_size: int, overlap: int) -> Iterator[dict]:

    if not isinstance(text, str):
        raise TypeError("Text must be a string")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero")
    if overlap < 0:
        raise ValueError("Overlap cannot be negative")

    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")

    if not text.strip():
        return 
    words = text.split()

    step_size = chunk_size - overlap

    start = 0
    chunk_id = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))

        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)

        chunk_record = {
            "chunk_id": chunk_id,
            "text": chunk_text,
            "start_word": start,
            "end_word": end
        }

        yield chunk_record

        if end == len(words):
            break

        start += step_size
        chunk_id += 1

TOKENIZER = AutoTokenizer.from_pretrained("openai-community/gpt2")

def token_based_chunking(
    text: str,
    chunk_size: int,
    overlap: int
) -> list[dict]:

    if not isinstance(text, str):
        raise TypeError("Text must be a string")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero")

    if overlap < 0:
        raise ValueError("Overlap cannot be negative")

    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")

    if not text.strip():
        return []

    token_ids = TOKENIZER.encode(
        text,
        add_special_tokens=False
    )

    chunks = []
    step_size = chunk_size - overlap

    start = 0
    chunk_id = 0

    while start < len(token_ids):

        end = min(start + chunk_size, len(token_ids))

        chunk_token_ids = token_ids[start:end]

        chunk_text = TOKENIZER.decode(chunk_token_ids)

        chunk_record = {
            "chunk_id": chunk_id,
            "text": chunk_text,
            "start_token": start,
            "end_token": end
        }

        chunks.append(chunk_record)

        if end == len(token_ids):
            break

        start += step_size
        chunk_id += 1

    return chunks

                         

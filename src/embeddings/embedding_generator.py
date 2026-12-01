
import numpy as np

from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
DEFAULT_BATCH_SIZE = 64


def load_embedding_model():

    model = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device="cpu"
    )

    return model


def generate_embedding(model, text: str):

    if not isinstance(text, str):
        raise TypeError("Text must be a string")

    if not text.strip():
        raise ValueError("Text cannot be empty")

    embedding = model.encode(
        text,
        convert_to_numpy=True
    )

    if embedding.shape != (EMBEDDING_DIMENSION,):
        raise ValueError("Unexpected embedding dimensions")

    if not np.isfinite(embedding).all():
        raise ValueError("Embedding contains NaN or infinity values")

    return embedding


# def generate_embeddings(model, texts: list[str]):

#     if not isinstance(texts, list):
#         raise TypeError("Texts must be a list")

#     if not texts:
#         raise ValueError("Texts list cannot be empty")

#     for text in texts:

#         if not isinstance(text, str):
#             raise TypeError("Every item must be a string")

#         if not text.strip():
#             raise ValueError("Text items cannot be empty")

#     embeddings = model.encode(
#         texts,
#         convert_to_numpy=True,
#         batch_size=32,
#         show_progress_bar=False
#     )

#     expected_shape = (len(texts), EMBEDDING_DIMENSION)

#     if embeddings.shape != expected_shape:
#         raise ValueError("Unexpected embedding dimensions")

#     if not np.isfinite(embeddings).all():
#         raise ValueError("Embeddings contain NaN or infinity values")

#     return embeddings


def attach_embeddings_to_chunks(chunks, embeddings):

    if not isinstance(chunks, list):
        raise TypeError("Chunks must be a list")

    if not isinstance(embeddings, np.ndarray):
        raise TypeError("Embeddings must be a NumPy array")

    if len(chunks) == 0:
        raise ValueError("Chunks list cannot be empty")

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings count must match")

    expected_shape = (len(chunks), EMBEDDING_DIMENSION)

    if embeddings.shape != expected_shape:
        raise ValueError("Unexpected embedding dimensions")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinity values")

    enriched_chunks = []

    for index, chunk in enumerate(chunks):

        if not isinstance(chunk, dict):
            raise TypeError("Every chunk must be a dictionary")

        if "chunk_id" not in chunk:
            raise ValueError("Missing chunk_id")

        if "document_id" not in chunk:
            raise ValueError("Missing document_id")

        if type(chunk["chunk_id"]) is not int or chunk["chunk_id"] < 0:
            raise ValueError("Invalid chunk_id")

        if (
            not isinstance(chunk["document_id"], str)
            or not chunk["document_id"].strip()
        ):
            raise ValueError("Invalid document_id")

        enriched_chunk = chunk.copy()

        enriched_chunk["embedding"] = embeddings[index].tolist()

        enriched_chunks.append(enriched_chunk)

    return enriched_chunks


# optimized code of generating model we have add defaul_size=64


def generate_embeddings(
    model,
    texts: list[str],
    batch_size: int = DEFAULT_BATCH_SIZE
):

    if not isinstance(texts, list):
        raise TypeError("Texts must be a list")

    if not texts:
        raise ValueError("Texts list cannot be empty")

    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("Batch size must be a positive integer")

    for text in texts:

        if not isinstance(text, str):
            raise TypeError("Every item must be a string")

        if not text.strip():
            raise ValueError("Text items cannot be empty")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        batch_size=batch_size,
        show_progress_bar=False
    )

    expected_shape = (len(texts), EMBEDDING_DIMENSION)

    if embeddings.shape != expected_shape:
        raise ValueError("Unexpected embedding dimensions")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinity values")

    return embeddings

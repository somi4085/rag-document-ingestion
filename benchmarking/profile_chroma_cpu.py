
import cProfile
import pstats
import io

import chromadb
import numpy as np

from pathlib import Path
from uuid import uuid4

from src.vector_store.chroma_store import store_chunks


PROJECT_ROOT = Path(__file__).resolve().parents[1]

BENCHMARK_DB_PATH = (
    PROJECT_ROOT / "data" / "vector_store_cpu"
)

BATCH_SIZES = [1, 8, 16, 32, 64, 128, 256]

TOTAL_CHUNKS = 256
EMBEDDING_DIMENSION = 384


def create_sample_chunks(total_chunks):

    rng = np.random.default_rng(seed=42)

    chunks = []

    for i in range(total_chunks):

        embedding = rng.random(
            EMBEDDING_DIMENSION,
            dtype=np.float32
        )

        chunks.append({
            "chunk_id": i,
            "document_id": "cpu_profile_document",
            "text": f"CPU profiling chunk number {i}",
            "start_word": i * 5,
            "end_word": (i + 1) * 5,
            "chunk_size": 5,
            "embedding": embedding
        })

    return chunks


def profile_chroma_insertion(batch_size, chunks, client):

    collection_name = (
        f"cpu_{batch_size}_{uuid4().hex[:8]}"
    )

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    profiler = cProfile.Profile()

    try:

        profiler.enable()

        for start in range(0, len(chunks), batch_size):

            batch = chunks[
                start:start + batch_size
            ]

            store_chunks(
                collection,
                batch
            )

        profiler.disable()

        stored_count = collection.count()

        assert stored_count == len(chunks)

        stats = pstats.Stats(profiler)

        output = io.StringIO()

        stats.stream = output

        stats.strip_dirs()
        stats.sort_stats("cumulative")
        stats.print_stats(20)

        return {
            "batch_size": batch_size,
            "total_calls": stats.total_calls,
            "primitive_calls": stats.prim_calls,
            "total_cpu_time": stats.total_tt,
            "profile_output": output.getvalue()
        }

    finally:

        client.delete_collection(
            name=collection_name
        )


def run_chroma_cpu_profile():

    BENCHMARK_DB_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(BENCHMARK_DB_PATH)
    )

    chunks = create_sample_chunks(
        TOTAL_CHUNKS
    )

    results = []

    for batch_size in BATCH_SIZES:

        result = profile_chroma_insertion(
            batch_size,
            chunks,
            client
        )

        results.append(result)

        print("\n" + "=" * 80)

        print(
            f"CPU PROFILE - BATCH SIZE {batch_size}"
        )

        print("=" * 80)

        print(
            f"Total calls: {result['total_calls']}"
        )

        print(
            f"Primitive calls: {result['primitive_calls']}"
        )

        print(
            f"Total CPU time: "
            f"{result['total_cpu_time']:.6f} seconds"
        )

        print("\nTop 20 cumulative functions:\n")

        print(result["profile_output"])

    return results


if __name__ == "__main__":

    profile_results = run_chroma_cpu_profile()

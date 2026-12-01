
import time
import tempfile
import chromadb
import numpy as np
from pathlib import Path
from uuid import uuid4

from src.vector_store.chroma_store import (
    create_chroma_collection,
    store_chunks
)


BATCH_SIZES = [1, 8, 16, 32, 64, 128, 256]

TOTAL_CHUNKS = 256
RUNS = 3
EMBEDDING_DIMENSION = 384
PROJECT_ROOT = Path(__file__).resolve().parents[1]

BENCHMARK_DB_PATH = (
    PROJECT_ROOT / "data" / "vector_store_benchmark"
)


def create_benchmark_chunks(total_chunks):

    rng = np.random.default_rng(seed=42)

    chunks = []

    for i in range(total_chunks):

        embedding = rng.random(
            EMBEDDING_DIMENSION,
            dtype=np.float32
        )

        chunk = {
            "chunk_id": i,
            "document_id": "benchmark_document",
            "text": f"This is benchmark chunk number {i}",
            "start_word": i * 5,
            "end_word": (i + 1) * 5,
            "chunk_size": 5,
            "embedding": embedding
        }

        chunks.append(chunk)

    return chunks


def benchmark_chroma_insertion(
    batch_size,
    chunks,
    client
):

    collection_name = (
        f"bench_{batch_size}_{uuid4().hex[:8]}"
    )

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    try:
        start_time = time.perf_counter()

        for start in range(0, len(chunks), batch_size):

            batch = chunks[
                start:start + batch_size
            ]

            store_chunks(
                collection,
                batch
            )

        end_time = time.perf_counter()

        total_time = end_time - start_time

        stored_count = collection.count()

        assert stored_count == len(chunks)

        throughput = len(chunks) / total_time

        return {
            "batch_size": batch_size,
            "total_chunks": stored_count,
            "latency_seconds": total_time,
            "throughput": throughput
        }

    finally:
        client.delete_collection(
            name=collection_name
        )


def run_chroma_benchmark():

    BENCHMARK_DB_PATH.mkdir(
    parents=True,
    exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(BENCHMARK_DB_PATH)
    )

    chunks = create_benchmark_chunks(
        TOTAL_CHUNKS
    )

    results = []

    for batch_size in BATCH_SIZES:

        run_times = []
        run_throughputs = []

        for run in range(RUNS):

            result = benchmark_chroma_insertion(
            batch_size,
            chunks,
            client
        )

            run_times.append(
                result["latency_seconds"]
            )

            run_throughputs.append(
                result["throughput"]
            )

        average_latency = (
            sum(run_times) / RUNS
        )

        average_throughput = (
            sum(run_throughputs) / RUNS
        )

        results.append({
            "batch_size": batch_size,
            "average_latency": average_latency,
            "average_throughput": average_throughput
        })

    print("\nCHROMADB INSERTION BENCHMARK")
    print("-" * 75)

    print(
        f"{'Batch Size':<15}"
        f"{'Latency (sec)':<20}"
        f"{'Throughput (chunks/sec)':<25}"
    )

    print("-" * 75)

    for result in results:

        print(
            f"{result['batch_size']:<15}"
            f"{result['average_latency']:<20.4f}"
            f"{result['average_throughput']:<25.2f}"
        )

    return results


if __name__ == "__main__":

    benchmark_results = run_chroma_benchmark()

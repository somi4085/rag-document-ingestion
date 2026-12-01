
import statistics
import tempfile
import time
from pathlib import Path

import chromadb
import numpy as np

from src.chunking.text_chunker import fixed_size_chunking
from src.ingestion.incremental_ingestion import ingest_document_incrementally
from src.vector_store.chroma_store import create_chroma_collection



def create_benchmark_environment(root):

    # In-memory ChromaDB client for benchmarking.
    client = chromadb.EphemeralClient()

    collection = create_chroma_collection(client)

    registry_path = root / "document_registry.json"

    return collection, registry_path



def create_benchmark_chunk_builder():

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
                "chunk_size": (
                    chunk["end_word"] - chunk["start_word"]
                ),
                "embedding": np.ones(
                    384,
                    dtype=np.float32
                )
            })

        return chunks

    return chunk_builder


def calculate_benchmark_results(execution_times):

    average_latency = statistics.mean(execution_times)

    total_time = sum(execution_times)

    throughput = len(execution_times) / total_time

    return {
        "iterations": len(execution_times),
        "average_latency": average_latency,
        "total_time": total_time,
        "throughput": throughput
    }


def print_benchmark_results(name, results):

    print(f"\n{name}")
    print("-" * 45)

    print(f"Iterations: {results['iterations']}")

    print(
        f"Average latency: "
        f"{results['average_latency'] * 1000:.4f} ms"
    )

    print(
        f"Total time: "
        f"{results['total_time']:.6f} seconds"
    )

    print(
        f"Throughput: "
        f"{results['throughput']:.2f} documents/second"
    )



def benchmark_new_document(iterations=20, profiler=None):

    execution_times = []

    chunk_builder = create_benchmark_chunk_builder()

    with tempfile.TemporaryDirectory() as temp_dir:

        root = Path(temp_dir)

        collection, registry_path = (
            create_benchmark_environment(root)
        )

        if profiler:
            profiler.enable()

        try:
            for index in range(iterations):

                document_path = root / f"new_document_{index}.txt"

                text = (
                    f"Company policies define employee "
                    f"responsibilities and workplace safety "
                    f"requirements document {index}"
                )

                start_time = time.perf_counter()

                result = ingest_document_incrementally(
                    collection=collection,
                    document_path=str(document_path),
                    text=text,
                    chunk_builder=chunk_builder,
                    registry_path=registry_path
                )

                end_time = time.perf_counter()

                assert result["status"] == "new"

                execution_times.append(end_time - start_time)

        finally:
            if profiler:
                profiler.disable()

    results = calculate_benchmark_results(execution_times)

    print_benchmark_results(
        "New Document Benchmark",
        results
    )

    return results




def benchmark_unchanged_document(iterations=20, profiler=None):

    execution_times = []

    chunk_builder = create_benchmark_chunk_builder()

    with tempfile.TemporaryDirectory() as temp_dir:

        root = Path(temp_dir)

        collection, registry_path = (
            create_benchmark_environment(root)
        )

        document_path = root / "unchanged_document.txt"

        text = (
            "Company policies define employee "
            "responsibilities and workplace safety requirements"
        )

        # Initial ingestion happens before profiling.
        ingest_document_incrementally(
            collection=collection,
            document_path=str(document_path),
            text=text,
            chunk_builder=chunk_builder,
            registry_path=registry_path
        )

        if profiler:
            profiler.enable()

        try:
            for _ in range(iterations):

                start_time = time.perf_counter()

                result = ingest_document_incrementally(
                    collection=collection,
                    document_path=str(document_path),
                    text=text,
                    chunk_builder=chunk_builder,
                    registry_path=registry_path
                )

                end_time = time.perf_counter()

                assert result["status"] == "unchanged"

                execution_times.append(end_time - start_time)

        finally:
            if profiler:
                profiler.disable()

    results = calculate_benchmark_results(execution_times)

    print_benchmark_results(
        "Unchanged Document Benchmark",
        results
    )

    return results




def benchmark_modified_document(iterations=20, profiler=None):

    execution_times = []

    chunk_builder = create_benchmark_chunk_builder()

    with tempfile.TemporaryDirectory() as temp_dir:

        root = Path(temp_dir)

        collection, registry_path = (
            create_benchmark_environment(root)
        )

        document_path = root / "modified_document.txt"

        original_text = (
            "Company policies define employee "
            "responsibilities and workplace safety"
        )

        # Initial ingestion happens before profiling.
        ingest_document_incrementally(
            collection=collection,
            document_path=str(document_path),
            text=original_text,
            chunk_builder=chunk_builder,
            registry_path=registry_path
        )

        if profiler:
            profiler.enable()

        try:
            for index in range(iterations):

                modified_text = (
                    f"Updated{index} company policies define "
                    f"employee responsibilities workplace"
                )

                start_time = time.perf_counter()

                result = ingest_document_incrementally(
                    collection=collection,
                    document_path=str(document_path),
                    text=modified_text,
                    chunk_builder=chunk_builder,
                    registry_path=registry_path
                )

                end_time = time.perf_counter()

                assert result["status"] == "modified"

                execution_times.append(end_time - start_time)

        finally:
            if profiler:
                profiler.disable()

    results = calculate_benchmark_results(execution_times)

    print_benchmark_results(
        "Modified Document Benchmark",
        results
    )

    return results



def run_incremental_benchmarks():

    print("\nINCREMENTAL INGESTION BENCHMARK")
    print("=" * 45)

    new_results = benchmark_new_document()

    unchanged_results = benchmark_unchanged_document()

    modified_results = benchmark_modified_document()

    print("\nBENCHMARK SUMMARY")
    print("=" * 45)

    print(
        f"New document: "
        f"{new_results['average_latency'] * 1000:.4f} ms"
    )

    print(
        f"Unchanged document: "
        f"{unchanged_results['average_latency'] * 1000:.4f} ms"
    )

    print(
        f"Modified document: "
        f"{modified_results['average_latency'] * 1000:.4f} ms"
    )


if __name__ == "__main__":

    run_incremental_benchmarks()

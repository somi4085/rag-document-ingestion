
import os
import cProfile
import pstats
import tracemalloc
import psutil
import pytest


from src.deduplication.document_deduplicator import (
    generate_content_hash,
    process_document_batch,
    process_documents_in_batches
)


# ============================================================
# 1. BENCHMARK DATASET
# ============================================================

@pytest.fixture(params=[100, 1000, 10000])
def document_batch(request):
    total_documents = request.param

    documents = []

    for index in range(total_documents):
        content = f"This is document content number {index // 2}"

        documents.append({
            "file_path": f"document_{index}.txt",
            "text": content
        })

    return documents


# ============================================================
# 2. ORIGINAL DEDUPLICATION BENCHMARK
# ============================================================

def test_document_deduplication_benchmark(document_batch, benchmark):

    result = benchmark(
        process_document_batch,
        document_batch,
        set()
    )

    total_documents = len(document_batch)

    expected_unique = total_documents // 2
    expected_duplicates = total_documents // 2

    assert len(result["unique_documents"]) == expected_unique
    assert len(result["duplicate_documents"]) == expected_duplicates
    assert len(result["invalid_documents"]) == 0


# ============================================================
# 3. CPU PROFILING
# ============================================================

def profile_document_deduplication(documents):

    profiler = cProfile.Profile()

    profiler.enable()

    result = process_document_batch(
        documents,
        set()
    )

    profiler.disable()

    stats = pstats.Stats(profiler)

    stats.strip_dirs()
    stats.sort_stats("cumulative")
    stats.print_stats(15)

    return {
        "unique_count": len(result["unique_documents"]),
        "duplicate_count": len(result["duplicate_documents"]),
        "invalid_count": len(result["invalid_documents"]),
        "total_calls": stats.total_calls,
        "total_time": stats.total_tt
    }


def test_profile_document_deduplication(document_batch):

    result = profile_document_deduplication(document_batch)

    print("\nCPU PROFILE SUMMARY:", result)

    assert result["unique_count"] == len(document_batch) // 2
    assert result["duplicate_count"] == len(document_batch) // 2


# ============================================================
# 4. MEMORY PROFILING - ORIGINAL BATCH FUNCTION
# ============================================================

def profile_document_memory(documents):

    process = psutil.Process(os.getpid())

    memory_before = process.memory_info().rss

    tracemalloc.start()

    try:
        result = process_document_batch(
            documents,
            set()
        )

        current_memory, peak_memory = tracemalloc.get_traced_memory()

    finally:
        tracemalloc.stop()

    memory_after = process.memory_info().rss

    return {
        "document_count": len(documents),
        "unique_count": len(result["unique_documents"]),
        "duplicate_count": len(result["duplicate_documents"]),
        "current_memory_mb": current_memory / (1024 * 1024),
        "peak_memory_mb": peak_memory / (1024 * 1024),
        "rss_before_mb": memory_before / (1024 * 1024),
        "rss_after_mb": memory_after / (1024 * 1024),
        "rss_delta_mb": (memory_after - memory_before) / (1024 * 1024)
    }


def test_profile_document_memory(document_batch):

    result = profile_document_memory(document_batch)

    print("\nMEMORY PROFILE:", result)

    assert result["unique_count"] == len(document_batch) // 2
    assert result["duplicate_count"] == len(document_batch) // 2


# ============================================================
# 5. GENERATE DOCUMENTS LAZILY
# ============================================================

def generate_documents(document_count):

    for index in range(document_count):

        content = f"This is document content number {index // 2}"

        yield {
            "file_path": f"document_{index}.txt",
            "text": content
        }


# ============================================================
# 6. ORIGINAL APPROACH - COMPLETE INPUT BATCH
# ============================================================

def run_original_deduplication(document_count):

    documents = list(
        generate_documents(document_count)
    )

    result = process_document_batch(
        documents,
        existing_hashes=set()
    )

    return {
        "unique_count": len(result["unique_documents"]),
        "duplicate_count": len(result["duplicate_documents"]),
        "invalid_count": len(result["invalid_documents"])
    }


# ============================================================
# 7. OPTIMIZED APPROACH - BATCH PROCESSING
# ============================================================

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

        # Discard processed batch results
        del batch_result

    return {
        "unique_count": unique_count,
        "duplicate_count": duplicate_count,
        "invalid_count": invalid_count
    }


# ============================================================
# 8. MEASURE PEAK MEMORY
# ============================================================

def measure_peak_memory(function, *args):

    tracemalloc.start()

    try:
        result = function(*args)

        current_memory, peak_memory = tracemalloc.get_traced_memory()

    finally:
        tracemalloc.stop()

    return {
        "result": result,
        "current_memory_mb": current_memory / (1024 * 1024),
        "peak_memory_mb": peak_memory / (1024 * 1024)
    }


# ============================================================
# 9. ORIGINAL VS OPTIMIZED MEMORY COMPARISON
# ============================================================

@pytest.mark.parametrize(
    "batch_size",
    [500,1000,2000,5000,10000]
)
def test_deduplication_memory_comparison(batch_size):

    document_count = 10000

    # Measure original approach
    original = measure_peak_memory(
        run_original_deduplication,
        document_count
    )

    # Measure optimized approach
    optimized = measure_peak_memory(
        run_batched_deduplication,
        document_count,
        batch_size
    )

    original_result = original["result"]
    optimized_result = optimized["result"]

    # Verify both approaches produce identical results
    assert original_result == optimized_result

    assert original_result["unique_count"] == 5000
    assert original_result["duplicate_count"] == 5000
    assert original_result["invalid_count"] == 0

    original_peak = original["peak_memory_mb"]
    optimized_peak = optimized["peak_memory_mb"]

    memory_reduction = (
        (original_peak - optimized_peak) / original_peak
    ) * 100 if original_peak > 0 else 0

    print(f"\nDocuments: {document_count}")

    print(
        f"Original peak memory: "
        f"{original_peak:.4f} MB"
    )

    print(
        f"Batched peak memory: "
        f"{optimized_peak:.4f} MB"
    )

    print(
        f"Memory reduction: "
        f"{memory_reduction:.2f}%"
    )



def profile_batched_deduplication(document_count, batch_size):

    documents = generate_documents(document_count)

    profiler = cProfile.Profile()

    unique_count = 0
    duplicate_count = 0
    invalid_count = 0

    profiler.enable()

    for batch_result in process_documents_in_batches(
        documents,
        existing_hashes=set(),
        batch_size=batch_size
    ):

        unique_count += len(batch_result["unique_documents"])
        duplicate_count += len(batch_result["duplicate_documents"])
        invalid_count += len(batch_result["invalid_documents"])

        del batch_result

    profiler.disable()

    stats = pstats.Stats(profiler)

    stats.strip_dirs()
    stats.sort_stats("cumulative")
    stats.print_stats(15)

    return {
        "unique_count": unique_count,
        "duplicate_count": duplicate_count,
        "invalid_count": invalid_count,
        "total_calls": stats.total_calls,
        "total_time": stats.total_tt
    }


def test_profile_batched_deduplication():

    result = profile_batched_deduplication(
        document_count=10000,
        batch_size=1000
    )

    print("\nBATCHED CPU PROFILE SUMMARY:", result)

    assert result["unique_count"] == 5000
    assert result["duplicate_count"] == 5000
    assert result["invalid_count"] == 0



def test_original_deduplication_cpu_benchmark(benchmark):

    result = benchmark(
        run_original_deduplication,
        10000
    )

    assert result["unique_count"] == 5000
    assert result["duplicate_count"] == 5000
    assert result["invalid_count"] == 0

@pytest.mark.parametrize(
        "batch_size",
        [500,1000,2000,5000,10000]
)


def test_optimized_deduplication_cpu_benchmark(benchmark,batch_size):

    result = benchmark(
        run_batched_deduplication,
        10000,
        batch_size
    )

    assert result["unique_count"] == 5000
    assert result["duplicate_count"] == 5000
    assert result["invalid_count"] == 0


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

def test_last_incomplete_batch_is_processed():
    documents = [
        {"text": "Document A"},
        {"text": "Document B"},
        {"text": "Document C"},
        {"text": "Document D"},
        {"text": "Document E"}
    ]

    results = list(
        process_documents_in_batches(
            documents,
            existing_hashes=set(),
            batch_size=2
        )
    )
    assert len(results) == 3

    batch_size = [
        len(results["unique_documents"])
        for result in results   
    ]

    assert batch_size == [2,2,1]
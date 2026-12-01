import tracemalloc
import psutil
import os
from src.ingestion.file_discovery import discover_files,discover_files_optimized

def test_file_discovery_benchmark(tmp_path, benchmark):

    # Step 1: Create 1000 files (outside benchmark)
    for i in range(1000):
        file = tmp_path / f"document_{i}.txt"
        file.write_text(f"This is document number {i}")

    # Step 2: Benchmark only file discovery
    result = benchmark(discover_files, str(tmp_path))

    # Step 3: Verify correctness
    assert len(result) == 1000



def test_file_discovery_benchmark(tmp_path,benchmark):
    for i in range(1000):
        file = tmp_path / f"document_{i}.txt"
        file.write_text(f"This is document number {i}")

    tracemalloc.start()

    try:
        result = discover_files(str(tmp_path))
        current_memory, peak_memory = tracemalloc.get_traced_memory()

        peak_memory_mb = peak_memory / (1024*1024)

        print(f"Current memory: {current_memory/(1024*1024):.4f} MB")
        print(f"Peak memory: {peak_memory_mb:.4f} MB")

        assert len(result) == 1000
    finally:
        tracemalloc.stop()

def test_file_discovery_memory_psutil(tmp_path):
    for i in range(1000):
        file = tmp_path / f"document_{i}.txt"
        file.write_text(f"This is document number {i}")

    process = psutil.Process(os.getpid())

    memory_before = process.memory_info().rss

    result = discover_files(str(tmp_path))

    memory_after = process.memory_info().rss

    memory_used = (memory_after - memory_before)/(1024*1024)

    print(f"RSS Before: {memory_before / (1024*1024):.2f} MB")
    print(f"RSS after: {memory_after / (1024*1024):.2f} MB")
    print(f"RSS difference: {memory_used:.4f} MB")

    assert len(result) == 1000
def test_original_and_optimized_results_match(tmp_path):

    # Create nested directories
    folder1 = tmp_path / "folder1"
    folder2 = tmp_path / "folder1" / "nested"
    folder3 = tmp_path / "folder2"

    folder2.mkdir(parents=True)
    folder3.mkdir(parents=True)

    # Create sample files
    (tmp_path / "sample.txt").write_text("Hello World")

    (folder1 / "document.pdf").write_text("PDF content")

    (folder2 / "report.docx").write_text("DOCX content")

    (folder3 / "empty.txt").write_text("")

    # Run original implementation
    original_result = discover_files(str(tmp_path))

    # Run optimized implementation
    optimized_result = discover_files_optimized(str(tmp_path))

    # Sort results by file path for comparison
    original_result.sort(key=lambda x: x["file_path"])
    optimized_result.sort(key=lambda x: x["file_path"])

    # Compare total discovered files
    assert len(original_result) == len(optimized_result)

    # Compare complete metadata records
    assert original_result == optimized_result

    # Verify expected number of files
    assert len(original_result) == 4


from src.ingestion.file_discovery import (
    discover_files,
    discover_files_optimized
)


def test_original_discovery_10000_files(tmp_path, benchmark):

    for i in range(10000):
        file_path = tmp_path / f"document_{i}.txt"
        file_path.write_text(f"Document number {i}")

    result = benchmark(discover_files, str(tmp_path))

    assert len(result) == 10000


def test_optimized_discovery_10000_files(tmp_path, benchmark):

    for i in range(10000):
        file_path = tmp_path / f"document_{i}.txt"
        file_path.write_text(f"Document number {i}")

    result = benchmark(discover_files_optimized, str(tmp_path))

    assert len(result) == 10000

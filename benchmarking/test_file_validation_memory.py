
import tracemalloc
import psutil
import os
from src.ingestion.file_validator import validate_file


def test_file_validation_memory(tmp_path):
    file_records = []

    # Create 1000 sample files
    for i in range(1000):
        file_path = tmp_path / f"document_{i}.txt"
        file_path.write_text(f"Document number {i}")

        file_records.append({
            "file_path": str(file_path)
        })

    tracemalloc.start()

    try:
        results = [
            validate_file(record)
            for record in file_records
        ]

        current_memory, peak_memory = tracemalloc.get_traced_memory()

        print(f"\nCurrent Memory: {current_memory / (1024 * 1024):.4f} MB")
        print(f"Peak Memory: {peak_memory / (1024 * 1024):.4f} MB")

        assert len(results) == 1000

    finally:
        tracemalloc.stop()


def test_file_validation_rss_memory(tmp_path):
    file_records = []

    for i in range(1000):
        file_path = tmp_path /f"document_i{i}.txt"
        file_path.write_text(f"Document number {i}")

        file_records.append({
            "file_path":str(file_path)
        })

    process = psutil.Process(os.getpid())

    memory_before = process.memory_info().rss

    results = [
        validate_file(record)
        for record in file_records
    ]

    memory_after = process.memory_info().rss

    memory_delta = memory_after - memory_before

    print(f"Before: {memory_before / (1024*1024):.4f} MB")
    print(f"After : {memory_after/ (1024*1024):.4f} MB")
    print(f"RSS memory delta: {memory_delta / (1024*1024):.4f} MB")

    assert len(results) == 1000
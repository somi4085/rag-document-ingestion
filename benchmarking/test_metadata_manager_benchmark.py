import time
import statistics
import gc
import tracemalloc
import psutil
import cProfile
import pstats
from src.metadata.metadata_manager import create_chunk_metadata, create_document_metadata

def benchmark_chunk_metadata():
    document_id = "benchmark-doc-123"

    chunks = [
        {
            "chunk_id":i,
            "text":f"This is simple chunk number {i}",
            "start_word": i*80,
            "end_word": (i*80) + 100,
        }
        for i in range(10000)
    ]

    execution_times = []

    for _ in range(5):
        start_time = time.perf_counter()

        meta_records = [
            create_chunk_metadata(chunk,document_id)
            for chunk in chunks
        ]

        end_time = time.perf_counter()
        execution_time = end_time - start_time
        execution_times.append(execution_time)

        assert len(meta_records) == 10000

    average_latency = statistics.mean(execution_times)
    throughput = len(chunks) / average_latency

    print("\nChunk Metadata Benchmark")
    print("------------------------")
    print(f"Total chunks: {len(chunks)}")
    print(f"Average latency: {average_latency:.6f} seconds")
    print(f"Throughput: {throughput:.2f} records/second")

def benchmark_document_metadata():

    file_record = {
        "file_name": "benchmark.txt",
        "file_path": "data/benchmark.txt",
        "extension": ".txt",
        "file_size": 102400
    }

    execution_times = []

    for _ in range(10000):
        start_time = time.perf_counter()

        result = create_document_metadata(
            file_record=file_record,
            total_chunks=100
        )

        end_time = time.perf_counter()

        execution_times.append(end_time - start_time)

        assert result["document_id"]
    average_latency = statistics.mean(execution_times)

    throughput = 1 / average_latency
    print(f"Total documents: {len(execution_times)}")
    print(f"Average latency: {average_latency * 1000:.6f} ms")
    print(f"Throughput: {throughput:.2f} records/second")


def memory_profile_chunk_metadata():

    document_id = "memory-test-doc"

    chunks = [
        {
            "chunk_id": i,
            "text": f"This is sample chunk number {i}",
            "start_word": i * 80,
            "end_word": (i * 80) + 100
        }
        for i in range(10000)
    ]

    process = psutil.Process()

    gc.collect()

    tracemalloc.start()

    rss_before = process.memory_info().rss

    metadata_records = [
        create_chunk_metadata(chunk, document_id)
        for chunk in chunks
    ]

    rss_after = process.memory_info().rss

    current_memory, peak_memory = tracemalloc.get_traced_memory()

    tracemalloc.stop()

    print("\nChunk Metadata Memory Profile")
    print("-----------------------------")
    print(f"Records: {len(metadata_records)}")
    print(f"Current Python memory: {current_memory / (1024 ** 2):.4f} MB")
    print(f"Peak Python memory: {peak_memory / (1024 ** 2):.4f} MB")
    print(f"RSS memory before: {rss_before / (1024 ** 2):.4f} MB")
    print(f"RSS memory after: {rss_after / (1024 ** 2):.4f} MB")
    print(f"RSS memory increase: {(rss_after - rss_before) / (1024 ** 2):.4f} MB")


def memory_profile_document_metadata():

    file_record = {
        "file_name": "memory_test.txt",
        "file_path": "data/memory_test.txt",
        "extension": ".txt",
        "file_size": 102400
    }

    process = psutil.Process()

    gc.collect()

    tracemalloc.start()

    rss_before = process.memory_info().rss

    metadata_records = [
        create_document_metadata(file_record, 100)
        for _ in range(10000)
    ]

    rss_after = process.memory_info().rss

    current_memory, peak_memory = tracemalloc.get_traced_memory()

    tracemalloc.stop()

    print("\nDocument Metadata Memory Profile")
    print("--------------------------------")
    print(f"Records: {len(metadata_records)}")
    print(f"Current Python memory: {current_memory / (1024 ** 2):.4f} MB")
    print(f"Peak Python memory: {peak_memory / (1024 ** 2):.4f} MB")
    print(f"RSS memory before: {rss_before / (1024 ** 2):.4f} MB")
    print(f"RSS memory after: {rss_after / (1024 ** 2):.4f} MB")
    print(f"RSS memory increase: {(rss_after - rss_before) / (1024 ** 2):.4f} MB")


def profile_document_metadata():

    file_record = {
        "file_name": "profile.txt",
        "file_path": "data/profile.txt",
        "extension": ".txt",
        "file_size": 102400
    }

    profiler = cProfile.Profile()

    profiler.enable()

    for _ in range(10000):
        create_document_metadata(file_record, 100)

    profiler.disable()

    print("\nDocument Metadata CPU Profile")
    print("-----------------------------")

    stats = pstats.Stats(profiler)
    stats.sort_stats("cumulative")
    stats.print_stats(15)


def profile_chunk_metadata():

    document_id = "profile-doc"

    chunks = [
        {
            "chunk_id": i,
            "text": f"Sample chunk {i}",
            "start_word": i * 80,
            "end_word": i * 80 + 100
        }
        for i in range(10000)
    ]

    profiler = cProfile.Profile()

    profiler.enable()

    for chunk in chunks:
        create_chunk_metadata(chunk, document_id)

    profiler.disable()

    print("\nChunk Metadata CPU Profile")
    print("--------------------------")

    stats = pstats.Stats(profiler)
    stats.sort_stats("cumulative")
    stats.print_stats(15)



if __name__ == "__main__":
    benchmark_document_metadata()
    benchmark_chunk_metadata()
    memory_profile_document_metadata()
    memory_profile_chunk_metadata()

    profile_chunk_metadata()
    profile_document_metadata()


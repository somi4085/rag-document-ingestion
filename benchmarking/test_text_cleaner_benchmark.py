import pytest
import os
import io
import pstats
import tracemalloc
import psutil
import cProfile

from src.cleaning.text_cleaner import clean_text

@pytest.fixture
def small_text():
    return (
        "  This is a sample document with    extra spaces.  "
        "\n\n"
    ) * 20


def test_benchmark_clean_text(benchmark, small_text):
    result = benchmark(clean_text, small_text)

    assert isinstance(result, dict)
    assert result["is_empty"] is False
    assert result["text"] != ""

@pytest.fixture
def medium_text():
    return (
        "  This is a sample document with    extra spaces.  "
        "\n\n"
    ) * 200


@pytest.fixture
def large_text():
    return (
        "  This is a sample document with    extra spaces.  "
        "\n\n"
    ) * 2000

def test_benchmark_clean_text_medium(benchmark, medium_text):
    result = benchmark(clean_text, medium_text)

    assert result["is_empty"] is False
    assert result["text"] != ""


def test_benchmark_clean_text_large(benchmark, large_text):
    result = benchmark(clean_text, large_text)

    assert result["is_empty"] is False
    assert result["text"] != ""


def calculate_throughput(text_length: int, mean_latency_us: float) -> float:
    if mean_latency_us <= 0:
        raise ValueError("Mean latency must be greater than zero")

    if text_length < 0:
        raise ValueError("Text length cannot be negative")

    latency_seconds = mean_latency_us / 1_000_000

    throughput = text_length / latency_seconds

    return throughput

def profile_cleaning_memory(text: str) -> dict:
    process = psutil.Process(os.getpid())

    # Process memory before cleaning
    rss_before = process.memory_info().rss

    tracemalloc.start()

    try:
        result = clean_text(text)

        current_memory, peak_memory = tracemalloc.get_traced_memory()

    finally:
        tracemalloc.stop()

    # Process memory after cleaning
    rss_after = process.memory_info().rss

    return {
        "is_empty": result["is_empty"],
        "current_memory_mb": current_memory / (1024 * 1024),
        "peak_memory_mb": peak_memory / (1024 * 1024),
        "rss_before_mb": rss_before / (1024 * 1024),
        "rss_after_mb": rss_after / (1024 * 1024),
        "rss_delta_mb": (rss_after - rss_before) / (1024 * 1024)
    }

def test_cleaning_memory_profile(small_text, medium_text, large_text):
    test_inputs = {
        "small": small_text,
        "medium": medium_text,
        "large": large_text
    }

    for name, text in test_inputs.items():
        result = profile_cleaning_memory(text)

        print(f"\n{name.upper()} INPUT")
        print(f"Input characters: {len(text)}")
        print(f"Current memory: {result['current_memory_mb']:.4f} MB")
        print(f"Peak memory: {result['peak_memory_mb']:.4f} MB")
        print(f"RSS before: {result['rss_before_mb']:.4f} MB")
        print(f"RSS after: {result['rss_after_mb']:.4f} MB")
        print(f"RSS delta: {result['rss_delta_mb']:.4f} MB")

        assert result["is_empty"] is False

def profile_cleaning_cpu(text: str) -> dict:
    profiler = cProfile.Profile()

    profiler.enable()

    result = clean_text(text)

    profiler.disable()

    stats = pstats.Stats(profiler)

    stats.strip_dirs()
    stats.sort_stats("cumulative")
    stats.print_stats()

    return {
        "is_empty": result["is_empty"],
        "total_calls": stats.total_calls,
        "primitive_calls": stats.prim_calls,
        "total_time": stats.total_tt
    }

def test_cleaning_cpu_profile(large_text):
    result = profile_cleaning_cpu(large_text)

    print("\nCPU PROFILING SUMMARY")
    print(f"Total function calls: {result['total_calls']}")
    print(f"Primitive calls: {result['primitive_calls']}")
    print(f"Total execution time: {result['total_time']:.6f} seconds")

    assert result["is_empty"] is False
    assert result["total_calls"] > 0
    assert result["total_time"] >= 0
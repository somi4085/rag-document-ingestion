
import pytest
import time
import tracemalloc
import cProfile
import pstats
import io

from src.chunking.text_chunker import fixed_size_chunking, fixed_size_generator_chunk, token_based_chunking

@pytest.fixture(params=[1000, 10000, 100000])
def document_text(request):
    word_count = request.param
    return " ".join(f"word{i}" for i in range(word_count))


def calculate_throughput(word_count, latency_seconds):
    if latency_seconds <= 0:
        raise ValueError("Latency must be greater than zero")

    return word_count / latency_seconds


def measure_peak_memory(text):
    tracemalloc.start()

    chunks = fixed_size_chunking(
        text=text,
        chunk_size=100,
        overlap=20
    )

    current_memory, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "chunk_count": len(chunks),
        "current_memory_mb": current_memory / (1024 * 1024),
        "peak_memory_mb": peak_memory / (1024 * 1024)
    }


def test_fixed_size_chunking_benchmark(document_text, benchmark):
    def run_chunking():
        return fixed_size_chunking(
            text=document_text,
            chunk_size=100,
            overlap=20
        )

    chunks = benchmark(run_chunking)

    assert len(chunks) > 0


def test_chunking_throughput(document_text):
    word_count = len(document_text.split())

    start_time = time.perf_counter()

    chunks = fixed_size_chunking(
        text=document_text,
        chunk_size=100,
        overlap=20
    )

    end_time = time.perf_counter()

    latency_seconds = end_time - start_time

    throughput = calculate_throughput(
        word_count,
        latency_seconds
    )

    assert len(chunks) > 0
    assert throughput > 0

    print(f"Word count: {word_count}")
    print(f"Latency: {latency_seconds:.6f} seconds")
    print(f"Throughput: {throughput:.2f} words/second")


def test_chunking_memory(document_text):
    memory_result = measure_peak_memory(document_text)

    assert memory_result["chunk_count"] > 0
    assert memory_result["peak_memory_mb"] > 0

    print(f"Chunks: {memory_result['chunk_count']}")
    print(
        f"Current memory: "
        f"{memory_result['current_memory_mb']:.4f} MB"
    )
    print(
        f"Peak memory: "
        f"{memory_result['peak_memory_mb']:.4f} MB"
    )

def profile_chunking_cpu(text):
    profiler = cProfile.Profile()

    profiler.enable()

    chunks = fixed_size_chunking(
        text=text,
        chunk_size=100,
        overlap=20
    )
    profiler.disable()

    stats = pstats.Stats(profiler)

    stats.strip_dirs()
    stats.sort_stats("cumulative")

    stats.print_stats()

    return {
        "chunk_count": len(chunks),
        "total_calls": stats.total_calls,
        "primitive_calls": stats.prim_calls,
        "total_time": stats.total_tt
    }

def test_chunking_cpu_profile(document_text):
    profile_result = profile_chunking_cpu(document_text)

    assert profile_result["chunk_count"] > 0
    assert profile_result["total_calls"] > 0
    assert profile_result["total_time"] > 0

    print(f"Chunks: {profile_result['chunk_count']}")
    print(f"Total calls: {profile_result['total_calls']}")
    print(f"Primitive calls: {profile_result['primitive_calls']}")
    print(f"Total CPU time: {profile_result['total_time']:.6f} seconds")


def run_normal_chunking(text):
    chunks = fixed_size_chunking(
        text=text,
        chunk_size=100,
        overlap=20
    )

    return len(chunks)

def run_generator_chunking(text):
    chunk_count = 0

    for chunk in fixed_size_generator_chunk(
        text=text,
        chunk_size=100,
        overlap=20
    ):
        chunk_count += 1

    return chunk_count

def test_normal_and_generator_chunk_count():
    text = " ".join(f"word{i}" for i in range(10000))

    normal_count = run_normal_chunking(text)
    generator_count = run_generator_chunking(text)

    assert normal_count == generator_count

def measure_normal_chunking_memory(text):
    tracemalloc.start()
    try:
        chunk_count = run_normal_chunking(text)


        current_memory, peak_memory = tracemalloc.get_traced_memory()
        return {
            "chunk_count": chunk_count,
            "current_memory_mb": current_memory / (1024 * 1024),
            "peak_memory_mb": peak_memory / (1024 * 1024)
        }
    finally:
        tracemalloc.stop()

def measure_generator_chunking_memory(text):
    tracemalloc.start()

    try:

        chunk_count = run_normal_chunking(text)

        current_memmory, peak_memory = tracemalloc.get_traced_memory()

        return {
            "chunk_count": chunk_count,
            "current_memory_mb": current_memmory / (1024 * 1024),
            "peak_memory_mb": peak_memory / (1024 * 1024)
        }
    finally:
        tracemalloc.stop()

def measure_generator_chunking_memory(text):
    tracemalloc.start()

    chunk_count = run_generator_chunking(text)

    current_memory, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "chunk_count": chunk_count,
        "current_memory_mb": current_memory / (1024 * 1024),
        "peak_memory_mb": peak_memory / (1024 * 1024)
    }


def measure_token_chunking_memory(text):
    tracemalloc.start()

    try:
        chunks = token_based_chunking(
            text,
            chunk_size=100,
            overlap=20
        )

        current_memory, peak_memory = tracemalloc.get_traced_memory()

        return {
            "chunk_count": len(chunks),
            "current_memory_mb": current_memory / (1024 * 1024),
            "peak_memory_mb": peak_memory / (1024 * 1024)
        }

    finally:
        tracemalloc.stop()


def test_normal_vs_generator_memory():
    text = " ".join(f"word{i}" for i in range(100000))

    normal_result = measure_normal_chunking_memory(text)
    generator_result = measure_generator_chunking_memory(text)

    assert normal_result["chunk_count"] == generator_result["chunk_count"]

    memory_reduction = (
        (normal_result["peak_memory_mb"] - generator_result["peak_memory_mb"])
        / normal_result["peak_memory_mb"]
    ) * 100

    print("\nNormal Chunking:")
    print(normal_result)

    print("\nGenerator Chunking:")
    print(generator_result)

    print(f"\nPeak Memory Reduction: {memory_reduction:.2f}%")


def test_normal_chunking_latency(benchmark, document_text):
    if len(document_text.split()) != 100000:
        pytest.skip("Latency comparison uses 100,000 words")

    chunk_count = benchmark(run_normal_chunking, document_text)

    assert chunk_count == 1250

def test_generator_chunking_latency(benchmark, document_text):
    if len(document_text.split()) != 100000:
        pytest.skip("Latency comparison uses 100,000 words")

    chunk_count = benchmark(run_generator_chunking, document_text)

    assert chunk_count == 1250




def run_token_chunking(text):
    chunks = token_based_chunking(
        text,
        chunk_size=100,
        overlap=20
    )

    return len(chunks)


def test_token_chunking_latency(benchmark, document_text):
    chunk_count = benchmark(
        run_token_chunking,
        document_text
    )

    assert chunk_count > 0



def test_token_chunking_memory(document_text):
    if len(document_text.split()) != 100000:
        pytest.skip("Memory comparison uses 100,000 words")

    result = measure_token_chunking_memory(document_text)

    print("\nToken Chunking Memory Results:")
    print(f"Chunks: {result['chunk_count']}")
    print(f"Current Memory: {result['current_memory_mb']:.4f} MB")
    print(f"Peak Memory: {result['peak_memory_mb']:.4f} MB")

    assert result["chunk_count"] > 0
    assert result["peak_memory_mb"] > 0


def profile_token_chunking_cpu(text):
    profiler = cProfile.Profile()

    profiler.enable()

    chunks = token_based_chunking(
        text,
        chunk_size=100,
        overlap=20
    )

    profiler.disable()

    output = io.StringIO()

    stats = pstats.Stats(
        profiler,
        stream=output
    )

    stats.strip_dirs()
    stats.sort_stats("cumulative")
    stats.print_stats(20)

    return {
        "chunk_count": len(chunks),
        "profile_results": output.getvalue()
    }


def test_token_chunking_cpu_profile(document_text):
    if len(document_text.split()) != 100000:
        pytest.skip("CPU profiling uses 100,000 words")

    result = profile_token_chunking_cpu(document_text)

    print("\nToken Chunking CPU Profile:")
    print(f"Chunks: {result['chunk_count']}")
    print(result["profile_results"])

    assert result["chunk_count"] > 0
    assert result["profile_results"]

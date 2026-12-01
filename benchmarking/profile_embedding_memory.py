
import gc
import time
import threading
import tracemalloc
import psutil

from src.embeddings.embedding_generator import (
    load_embedding_model
)


BATCH_SIZES = [1, 8, 16, 32, 64]
NUMBER_OF_CHUNKS = 100


def create_sample_chunks():

    return [
        f"This is sample document chunk number {index}. "
        "It contains text for testing embedding generation memory."
        for index in range(NUMBER_OF_CHUNKS)
    ]


def monitor_peak_memory(process, stop_event, peak_memory):

    while not stop_event.is_set():

        current_memory = process.memory_info().rss / (1024 ** 2)

        peak_memory[0] = max(
            peak_memory[0],
            current_memory
        )

        time.sleep(0.01)


def profile_embedding_memory(model, texts, batch_size):

    process = psutil.Process()

    gc.collect()

    # Baseline process memory
    baseline_memory = process.memory_info().rss / (1024 ** 2)

    peak_memory = [baseline_memory]

    stop_event = threading.Event()

    # Start Python memory tracking
    tracemalloc.start()

    # Start RSS monitoring
    monitor_thread = threading.Thread(
        target=monitor_peak_memory,
        args=(process, stop_event, peak_memory)
    )

    monitor_thread.start()

    start_time = time.perf_counter()

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        batch_size=batch_size,
        show_progress_bar=False
    )

    end_time = time.perf_counter()

    # Stop monitoring
    stop_event.set()
    monitor_thread.join()

    # Capture Python memory statistics
    current_python_memory, peak_python_memory = tracemalloc.get_traced_memory()

    tracemalloc.stop()

    # Final RSS
    final_memory = process.memory_info().rss / (1024 ** 2)

    return {
        "batch_size": batch_size,
        "latency": end_time - start_time,
        "baseline_memory_mb": baseline_memory,
        "peak_rss_mb": peak_memory[0],
        "final_rss_mb": final_memory,
        "rss_increase_mb": peak_memory[0] - baseline_memory,
        "python_current_mb": current_python_memory / (1024 ** 2),
        "python_peak_mb": peak_python_memory / (1024 ** 2),
        "embedding_shape": embeddings.shape
    }


def main():

    print("Loading embedding model...")

    model = load_embedding_model()

    texts = create_sample_chunks()

    # Warm-up
    model.encode(
        texts[:5],
        convert_to_numpy=True,
        show_progress_bar=False
    )

    results = []

    for batch_size in BATCH_SIZES:

        print(f"\nProfiling batch size: {batch_size}")

        result = profile_embedding_memory(
            model=model,
            texts=texts,
            batch_size=batch_size
        )

        results.append(result)

    print("\nEmbedding Memory Profiling Results")
    print("=" * 85)

    for result in results:

        print(f"\nBatch Size: {result['batch_size']}")

        print(
            f"Latency: "
            f"{result['latency']:.4f} seconds"
        )

        print(
            f"Baseline RSS: "
            f"{result['baseline_memory_mb']:.2f} MB"
        )

        print(
            f"Peak RSS: "
            f"{result['peak_rss_mb']:.2f} MB"
        )

        print(
            f"RSS Increase: "
            f"{result['rss_increase_mb']:.2f} MB"
        )

        print(
            f"Python Peak Memory: "
            f"{result['python_peak_mb']:.2f} MB"
        )

        print(
            f"Embedding Shape: "
            f"{result['embedding_shape']}"
        )

        print("-" * 85)


if __name__ == "__main__":
    main()

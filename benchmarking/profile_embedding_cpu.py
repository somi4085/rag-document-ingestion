
import cProfile
import pstats
import time

from src.embeddings.embedding_generator import (
    load_embedding_model
)


NUMBER_OF_CHUNKS = 100


def create_sample_chunks():

    return [
        f"This is sample document chunk number {index}. "
        "It contains text for testing embedding generation performance."
        for index in range(NUMBER_OF_CHUNKS)
    ]


def profile_embedding_cpu(model, texts, batch_size):

    profiler = cProfile.Profile()

    profiler.enable()

    start_time = time.perf_counter()

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        batch_size=batch_size,
        show_progress_bar=False
    )

    end_time = time.perf_counter()

    profiler.disable()

    total_time = end_time - start_time

    stats = pstats.Stats(profiler)

    stats.strip_dirs()
    stats.sort_stats("cumulative")

    print("\nCPU Profiling Results")
    print("=" * 75)

    stats.print_stats(20)

    return {
        "batch_size": batch_size,
        "chunk_count": len(embeddings),
        "total_calls": stats.total_calls,
        "primitive_calls": stats.prim_calls,
        "total_cpu_time": stats.total_tt,
        "wall_clock_time": total_time
    }


def main():

    print("Loading embedding model...")

    model = load_embedding_model()

    texts = create_sample_chunks()

    # Warm-up before profiling
    model.encode(
        texts[:5],
        convert_to_numpy=True,
        show_progress_bar=False
    )

    batch_sizes = [1, 8, 16, 32, 64]

    for batch_size in batch_sizes:

        print(f"\nProfiling batch size: {batch_size}")

        result = profile_embedding_cpu(
            model=model,
            texts=texts,
            batch_size=batch_size
        )

        print("\nSummary")
        print(f"Batch size: {result['batch_size']}")
        print(f"Chunks processed: {result['chunk_count']}")
        print(f"Total function calls: {result['total_calls']}")
        print(f"Primitive calls: {result['primitive_calls']}")
        print(f"CPU time: {result['total_cpu_time']:.4f} seconds")
        print(f"Wall-clock time: {result['wall_clock_time']:.4f} seconds")


if __name__ == "__main__":
    main()

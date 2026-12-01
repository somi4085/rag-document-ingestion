
import time
import numpy as np

from src.embeddings.embedding_generator import (
    load_embedding_model,
    generate_embeddings
)


BATCH_SIZES = [1, 8, 16, 32, 64]
NUMBER_OF_CHUNKS = 100
NUMBER_OF_RUNS = 3


def create_sample_chunks():

    return [
        f"This is sample document chunk number {index}. "
        "It contains text for testing embedding generation performance."
        for index in range(NUMBER_OF_CHUNKS)
    ]


def benchmark_embedding_generation():

    # Step 1: Load model only once
    model = load_embedding_model()

    # Step 2: Prepare sample chunks
    texts = create_sample_chunks()

    # Step 3: Warm-up model
    warmup_texts = texts[:5]

    generate_embeddings(
        model=model,
        texts=warmup_texts
    )

    results = []

    # Step 4: Test different batch sizes
    for batch_size in BATCH_SIZES:

        latencies = []

        for run in range(NUMBER_OF_RUNS):

            start_time = time.perf_counter()

            embeddings = generate_embeddings(
                model=model,
                texts=texts,
                batch_size=batch_size
            )

            end_time = time.perf_counter()

            latency = end_time - start_time

            latencies.append(latency)

            assert embeddings.shape == (NUMBER_OF_CHUNKS, 384)
            assert np.isfinite(embeddings).all()

        # Step 5: Calculate metrics
        average_latency = sum(latencies) / len(latencies)

        throughput = NUMBER_OF_CHUNKS / average_latency

        results.append({
            "batch_size": batch_size,
            "average_latency_seconds": average_latency,
            "throughput_chunks_per_second": throughput
        })

    return results


def main():

    benchmark_results = benchmark_embedding_generation()

    print("\nEmbedding Generation Benchmark")
    print("-" * 75)

    for result in benchmark_results:

        print(f"Batch Size: {result['batch_size']}")
        print(
            f"Average Latency: "
            f"{result['average_latency_seconds']:.4f} seconds"
        )
        print(
            f"Throughput: "
            f"{result['throughput_chunks_per_second']:.2f} chunks/sec"
        )
        print("-" * 75)


if __name__ == "__main__":
    main()

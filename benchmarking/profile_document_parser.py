import tempfile
import cProfile
import pstats
import tracemalloc
import psutil
import gc
import os
from pathlib import Path
from src.ingestion.document_parser import parse_markdown

def profile_markdown_parser():
    with tempfile.TemporaryDirectory() as temp_dir:
        file_path = Path(temp_dir) / "profile.md"

        content = "".join(
            f"## Heading {index}\n\n"
            f"This is a **Markdown benchmark paragraph** {index}.\n\n"
            f"- Python\n- PyTorch\n\n"
            for index in range(1000)
        )

        file_path.write_text(content, encoding="utf-8")

        profiler = cProfile.Profile()

        result = profiler.runcall(
            parse_markdown,
            str(file_path)
        )

        assert result["status"] == "success"

        stats = pstats.Stats(profiler)
        stats.strip_dirs()
        stats.sort_stats("cumulative")
        stats.print_stats(20)




import gc
import os
import tracemalloc
import psutil
import tempfile
from pathlib import Path

from src.ingestion.document_parser import (
    parse_markdown,
    parse_markdown_optimized
)


def measure_memory(parser, file_path):
    process = psutil.Process(os.getpid())

    gc.collect()

    rss_before = process.memory_info().rss / (1024 * 1024)

    tracemalloc.start()

    result = parser(str(file_path))

    current_memory, peak_memory = tracemalloc.get_traced_memory()

    rss_after = process.memory_info().rss / (1024 * 1024)

    tracemalloc.stop()

    assert result["status"] == "success"

    return {
        "current_memory": current_memory / (1024 * 1024),
        "peak_memory": peak_memory / (1024 * 1024),
        "rss_before": rss_before,
        "rss_after": rss_after,
        "rss_delta": rss_after - rss_before
    }


def profile_markdown_memory():
    with tempfile.TemporaryDirectory() as temp_dir:
        file_path = Path(temp_dir) / "memory_test.md"

        content = "".join(
            f"## Heading {index}\n\n"
            f"This is a **Markdown memory profiling paragraph** {index}.\n\n"
            f"- Python\n- PyTorch\n\n"
            for index in range(1000)
        )

        file_path.write_text(content, encoding="utf-8")

        original_results = measure_memory(
            parse_markdown,
            file_path
        )

        gc.collect()

        optimized_results = measure_memory(
            parse_markdown_optimized,
            file_path
        )

        print("\n----- Original Markdown Parser -----")

        for metric, value in original_results.items():
            print(f"{metric}: {value:.4f} MB")

        print("\n----- Optimized Markdown Parser -----")

        for metric, value in optimized_results.items():
            print(f"{metric}: {value:.4f} MB")


if __name__ == "__main__":
    profile_markdown_parser()
    profile_markdown_memory()

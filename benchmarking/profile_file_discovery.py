import cProfile
import tempfile
import pstats
from pathlib import Path
from src.ingestion.file_discovery import discover_files

def profile_file_discovery():
    with tempfile.TemporaryDirectory() as temp_dir:
        directory = Path(temp_dir)
        for i in range(1000):
            file_path = directory / f"documents_{i}.txt"
            file_path.write_text(f"This is document no {i}")

        profiler = cProfile.Profile()
        profiler.enable()
        result = discover_files(str(directory))
        print(f"Total files discovered: {len(result)}")

        stats = pstats.Stats(profiler)
        stats.sort_stats("cumulative")

        print("\n TOP 20 functions cumulative")
        stats.print_stats(20)
if __name__ == "__main__":
    profile_file_discovery()


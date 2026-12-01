
import cProfile
import pstats

from benchmarking.benchmark_incremental_ingestion import (
    benchmark_new_document,
    benchmark_unchanged_document,
    benchmark_modified_document
)


def profile_scenario(name, benchmark_function):

    profiler = cProfile.Profile()

    benchmark_function(
        iterations=5,
        profiler=profiler
    )

    stats = pstats.Stats(profiler)

    stats.strip_dirs()
    stats.sort_stats("cumulative")

    print(f"\n{name} CPU PROFILE")
    print("=" * 60)

    stats.print_stats(15)

    return {
        "total_calls": stats.total_calls,
        "primitive_calls": stats.prim_calls,
        "total_cpu_time": stats.total_tt
    }


def profile_incremental_ingestion():

    scenarios = [
        ("New Document", benchmark_new_document),
        ("Unchanged Document", benchmark_unchanged_document),
        ("Modified Document", benchmark_modified_document)
    ]

    for name, benchmark_function in scenarios:

        result = profile_scenario(
            name,
            benchmark_function
        )

        print("\nPROFILE SUMMARY")
        print("----------------")

        print(f"Scenario: {name}")
        print(f"Total calls: {result['total_calls']}")
        print(f"Primitive calls: {result['primitive_calls']}")
        print(f"CPU time: {result['total_cpu_time']:.6f} seconds")


if __name__ == "__main__":

    profile_incremental_ingestion()

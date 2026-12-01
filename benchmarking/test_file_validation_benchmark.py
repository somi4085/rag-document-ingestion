
from src.ingestion.file_discovery import discover_files
from src.ingestion.file_validator import validate_file

def validate_multiple_files(file_records):
    results = []

    for file_record in file_records:
        result=  validate_file(file_record)
        results.append(result)

    return results

def test_file_validation_benchmark(tmp_path,benchmark):
    file_records = []

    for i in range(1000):
        file_path = tmp_path / f"document_{i}.txt"
        file_path.write_text(f"Document number{i}")

        file_records.append({
            "file_path":str(file_path)
        })

    results = benchmark(validate_multiple_files, file_records)

    assert len(results) == 1000
    assert all(result["is_valid"] for result in results)


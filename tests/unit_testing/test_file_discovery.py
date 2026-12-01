
import pytest
from pathlib import Path

from src.ingestion.file_discovery import discover_files



def test_discover_files(tmp_path):
    # Arrange
    file1 = tmp_path / "sample1.txt"
    file2 = tmp_path / "sample2.pdf"

    file1.write_text("Hello RAG")
    file2.write_text("PDF sample")

    # Act
    result = discover_files(tmp_path)

    # Assert
    assert len(result) == 2


def test_discover_nested_files(tmp_path):
    nested_dir = tmp_path / "finance"
    nested_dir.mkdir()

    file = nested_dir / "invoice.txt"
    file.write_text("Invoice data")

    result = discover_files(tmp_path)

    assert len(result) == 1
    assert result[0]["file_name"] == "invoice.txt"


def test_empty_directory(tmp_path):
    result = discover_files(tmp_path)

    assert result == []


def test_missing_directory(tmp_path):
    missing_path = tmp_path / "missing"

    with pytest.raises(FileNotFoundError):
        discover_files(missing_path)


def test_path_is_file(tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("Sample data")

    with pytest.raises(NotADirectoryError):
        discover_files(file)


def test_file_metadata(tmp_path):
    file = tmp_path / "report.txt"
    content = "Hello RAG"
    file.write_text(content)

    result = discover_files(tmp_path)

    assert result[0]["file_name"] == "report.txt"
    assert result[0]["extension"] == ".txt"
    assert result[0]["file_size"] == file.stat().st_size
    assert result[0]["file_path"] == str(file)


def test_empty_file(tmp_path):
    file = tmp_path / "empty.txt"
    file.write_text("")

    result = discover_files(tmp_path)

    assert len(result) == 1
    assert result[0]["file_size"] == 0


def test_same_filename_in_different_directories(tmp_path):
    # Create two different directories
    nested_dir1 = tmp_path / "folder1"
    nested_dir2 = tmp_path / "folder2"

    nested_dir1.mkdir()
    nested_dir2.mkdir()

    # Create files with the same filename
    file1 = nested_dir1 / "report.txt"
    file2 = nested_dir2 / "report.txt"

    # Write different content
    file1.write_text("Hello world")
    file2.write_text("This is a finance record")

    # Discover files from the root directory
    result = discover_files(tmp_path)

    # Verify both files are discovered
    assert len(result) == 2

    # Verify both paths are different
    discovered_paths = [file["file_path"] for file in result]

    assert len(set(discovered_paths)) == 2

    # Verify both filenames are identical
    assert all(file["file_name"] == "report.txt" for file in result)


# hidden file discovery
def test_discover_hidden_files(tmp_path):
    # Create a hidden-style file
    hidden_file = tmp_path / ".env"

    # Write sample content
    hidden_file.write_text("API_KEY=sample123")

    # Discover files
    result = discover_files(tmp_path)

    # Verify hidden file is discovered
    assert len(result) == 1
    assert result[0]["file_name"] == ".env"

def test_large_number_of_files(tmp_path):

    for i in range(1000):
        file = tmp_path / f"document_{i}.txt"
        file.write_text(f"This is document number {i}")

    result = discover_files(tmp_path)

    assert len(result) == 1000





from src.ingestion.file_discovery import (
    discover_files,
    discover_files_optimized
)


def test_original_file_discovery_benchmark(tmp_path, benchmark):

    for i in range(1000):
        file = tmp_path / f"document_{i}.txt"
        file.write_text(f"This is document number {i}")

    result = benchmark(discover_files, str(tmp_path))

    assert len(result) == 1000


def test_optimized_file_discovery_benchmark(tmp_path, benchmark):

    for i in range(1000):
        file = tmp_path / f"document_{i}.txt"
        file.write_text(f"This is document number {i}")

    result = benchmark(discover_files_optimized, str(tmp_path))

    assert len(result) == 1000

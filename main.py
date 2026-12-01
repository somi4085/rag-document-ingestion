from src.ingestion.file_discovery import discover_files, discover_files_optimized

def main():
    directory_path = "data/raw"

    files = discover_files_optimized(directory_path)
    print(f"\nTotal files discovered: {len(files)}")

    for file in files:
        print(f"File name: {file['file_name']}")
        print(f"Extension: {file['extension']}")
        print(f"File Path: {file['file_path']}")
        print(f"File Size: {file['file_size']}")

if __name__ == "__main__":
    main()
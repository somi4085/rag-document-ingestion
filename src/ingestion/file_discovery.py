from pathlib import Path
import os


def discover_files(directory_path):
    directory = Path(directory_path)

    if not directory.exists():
        raise FileNotFoundError(f"Directory not found {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {directory}")
    discovered_files = []

    for file_path in directory.rglob("*"):
        if file_path.is_file():
            try:
                file_info = file_path.stat()

                file_record = {
                    "file_name": file_path.name,
                    "extension": file_path.suffix.lower(),
                    "file_path": str(file_path),
                    "file_size":file_info.st_size
                }

                discovered_files.append(file_record)
            except OSError as error:
                print(f"Unable to access file: {file_path}: {error}")

    return discovered_files

def  discover_files_optimized(directory_path: str) -> list[dict]:
    directory = Path(directory_path)

    if not directory.exists():
        raise FileNotFoundError(f"Directory is not found: {directory}")
    if not directory.is_dir():
        raise FileNotFoundError(f"Path is not a directory: {directory}")
    discovered_files = []

    def scan_directory(Current_directory):
        with os.scandir(Current_directory) as entries:
            for entry in entries:
                try:
                    if entry.is_file(follow_symlinks=False):
                        file_info = entry.stat(follow_symlinks=False)
                        file_record = {
                            "file_name":entry.name,
                            "extension":Path(entry.name).suffix.lower(),
                            "file_path":entry.path,
                            "file_size":file_info.st_size
                        }
                        discovered_files.append(file_record)

                    elif entry.is_dir(follow_symlinks=False):
                        scan_directory(entry.path)

                except OSError as error:
                    print(f"Unable to access {entry.path}:{error}")

    scan_directory(str(directory))
    return discovered_files
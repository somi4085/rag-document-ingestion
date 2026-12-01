from pathlib import Path


SUPPORTED_EXTENSIONS = {
    ".docx",
    ".pdf",
    ".txt",
    ".html",
    ".md"
}

FILE_SIGNATURES = {
    ".pdf": b"%PDF",
    ".png": b"\x89PNG\r\n\x1a\n",
    ".jpg": b"\xff\xd8\xff"
}
def validate_file(file_record: dict) -> dict:
    file_path = Path(file_record["file_path"])
    extension = file_path.suffix.lower()

    if not file_path.exists():
        return {
            "is_valid":False,
            "file_path":str(file_path),
            "reason":"File does not found"
        }
    

    if extension not in SUPPORTED_EXTENSIONS:
        return {
            "is_valid":False,
            "file_path":str(file_path),
            "reason": "Unsupported file format"
        }

    try:
        with open(file_path,"rb") as file:
            file.read(1)

    except OSError:
        return {
            "is_valid":False,
            "file_path":str(file_path),
            "reason":"File not readable"
        }
    try:
        if file_path.stat().st_size == 0:
            return {
                "is_valid":False,
                "file_path":str(file_path),
                "reason":"File is empty"
            }
    except OSError:
        return{
            "is_valid": False,
            "file_path": str(file_path),
            "reason": "Unable to access file metadata"
        }

    expected_signature = FILE_SIGNATURES.get(extension)
    if expected_signature is not None:
        try:
            with open(file_path,"rb") as file:
                actual_signature = file.read(len(expected_signature))

                if actual_signature != expected_signature:
                    return {
                        "is_valid": False,
                        "file_path": str(file_path),
                        "reason": "File signature does not match extension"
                    }
        except OSError:
            return {
                "is_valid":False,
                "file_path":str(file_path),
                "reason": "Unable to read signature"
            }
    return {
        "is_valid":True,
        "file_path":str(file_path),
        "reason":None
    }



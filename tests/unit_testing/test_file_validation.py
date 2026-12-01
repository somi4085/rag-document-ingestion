from src.ingestion.file_validator import validate_file

def test_valid_txt_file(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Hello world")

    file_record = {
        "file_path": str(file_path)
    }

    result = validate_file(file_record)

    assert result["is_valid"] == True
    assert result["reason"] is None

def test_unsupported_file_format(tmp_path):
    file_path = tmp_path/"image.jpg"
    file_path.write_text("Sample image content")

    file_record = {
        "file_path":str(file_path)
    }
    result = validate_file(file_record)

    assert result["is_valid"] is  False
    assert result["reason"] == "Unsupported file format"

def test_missing_file(tmp_path):
    file_path = tmp_path / "missing.txt"

    file_record = {
        "file_path":str(file_path)
    }

    result = validate_file(file_record)

    assert result["is_valid"] is False
    assert result["reason"] == "File does not found" 

def test_empty_file(tmp_path):
    file_path = tmp_path / "empty.txt"
    file_path.write_text("")

    file_record = {
        "file_path":str(file_path)
    }

    result = validate_file(file_record)

    assert result["is_valid"] is False
    assert result["reason"] == "File is empty"


def test_valid_pdf_signature(tmp_path):
    file_path = tmp_path/"sample.pdf"
    file_path.write_bytes(b"%PDF-1.7 sample content")

    file_record = {
        "file_path":str(file_path)
    }

    result = validate_file(file_record)

    assert result["is_valid"] is True
    assert result["reason"] is None

def test_invalid_pdf_signature(tmp_path):
    file_path = tmp_path / "invalid.pdf"
    file_path.write_bytes(b"This is plain text, not a PDF")

    file_record = {
        "file_path": str(file_path)
    }

    result = validate_file(file_record)

    assert result["is_valid"] is False
    assert result["reason"] == "File signature does not match extension"


def test_uppercase_extension(tmp_path):
    file_path = tmp_path / "REPORT.PDF"
    file_path.write_bytes(b"%PDF-1.7 sample content")

    file_record = {
        "file_path": str(file_path)
    }

    result = validate_file(file_record)

    assert result["is_valid"] is True
    assert result["reason"] is None


def test_file_without_extension(tmp_path):
    file_path = tmp_path / "document"
    file_path.write_text("Some content")

    file_record = {
        "file_path":str(file_path)
    }

    result = validate_file(file_record)

    assert result["is_valid"] is False
    assert result["reason"] == "Unsupported file format"


def test_pdf_with_only_signature(tmp_path):
    file_path = tmp_path / "signature_only.pdf"
    file_path.write_bytes(b"%PDF")

    file_record = {
        "file_path":str(file_path)
    }
    result = validate_file(file_record)

    assert result["is_valid"] is True

def test_multiple_dots_in_filename(tmp_path):
    file_path = tmp_path / "financial.report.2026.pdf"
    file_path.write_bytes(b"%PDF-1.7 sample content")

    file_record = {
        "file_path": str(file_path)
    }
    result = validate_file(file_record)

    assert result["is_valid"] is True
    assert result["reason"] is None

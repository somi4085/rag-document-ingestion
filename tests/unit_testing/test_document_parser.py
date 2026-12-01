import markdown
from unittest.mock import patch, MagicMock
from docx import Document
from src.ingestion.document_parser import parse_pdf, parse_docx, parse_txt, parse_markdown, parse_document
from src.ingestion import document_parser


def test_parse_valid_pdf():
    mock_page = MagicMock()
    mock_page.extract_text.return_value = "Hello World"

    mock_reader = MagicMock()
    mock_reader.pages = [mock_page]

    with patch(
        "src.ingestion.document_parser.PdfReader",
        return_value=mock_reader
    ):
        result = parse_pdf("sample.pdf")

    assert result["file_type"] == "pdf"
    assert result["status"] == "success"
    assert len(result["pages"]) == 1

    assert result["pages"][0]["page_number"] == 1
    assert result["pages"][0]["text"] == "Hello World"
    assert result["pages"][0]["status"] == "success"
    assert result["pages"][0]["error"] is None



def test_parse_empty_pdf_page():
    mock_page = MagicMock()
    mock_page.extract_text = MagicMock(return_value=" ")

    mock_reader = MagicMock()
    mock_reader.pages = [mock_page]

    with patch(
        "src.ingestion.document_parser.PdfReader",
        return_value=mock_reader
    ):
        result = parse_pdf("empty_page.pdf")

    assert result["pages"][0]["text"] == ""
    assert result["pages"][0]["status"] == "empty"
    assert result["pages"][0]["error"] is None


def test_parse_pdf_page_extraction_failure():
    first_page = MagicMock()
    first_page.extract_text = MagicMock(return_value="First Page")

    second_page = MagicMock()
    second_page.extract_text = MagicMock(
        side_effect=Exception("Page extraction failed")
    )

    third_page = MagicMock()
    third_page.extract_text = MagicMock(
        return_value = "Third page"
    )

    mock_reader = MagicMock()
    mock_reader.pages = [first_page, second_page, third_page]

    with patch(
        "src.ingestion.document_parser.PdfReader",
        return_value = mock_reader
    ):
        result = parse_pdf("partial_failure.pdf")

    assert result["status"] == "partial_success"
    assert len(result["pages"]) == 3

    assert result["pages"][0]["status"] == "success"
    assert result["pages"][1]["status"] == "failed"
    assert result["pages"][1]["error"] == "Page extraction failed"
    assert result["pages"][2]["status"] == "success"


def test_parse_corrupted_pdf():
    with patch(
        "src.ingestion.document_parser.PdfReader",
        side_effect=Exception("invalid PDF file")
    ):
        result = parse_pdf("corrupted.pdf")

    assert result["status"] == "failed"
    assert result["pages"] == []
    assert result["error"] == "invalid PDF file"


def test_parse_pdf_with_zero_pages():
    mock_reader = MagicMock()
    mock_reader.pages = []

    with patch(
        "src.ingestion.document_parser.PdfReader",
        return_value=mock_reader
    ):
        result = parse_pdf("zero_pages.pdf")

    assert result["status"] == "empty"
    assert result["pages"] == []
    assert result["error"] is None

def test_parse_pdf_with_all_empty_pages():
    first_page = MagicMock()
    first_page.extract_text = MagicMock(return_value="")

    second_page = MagicMock()
    second_page.extract_text = MagicMock(return_value="   ")

    mock_reader = MagicMock()
    mock_reader.pages = [first_page, second_page]

    with patch(
        "src.ingestion.document_parser.PdfReader",
        return_value=mock_reader
    ):
        result = parse_pdf("all_empty.pdf")
        print("\nDEBUG RESULT:", result)

    assert result["status"] == "empty"
    assert len(result["pages"]) == 2

    assert all(
        page["status"] == "empty"
        for page in result["pages"]
    )

def test_parse_pdf_with_empty_and_successful_pages():
    first_page = MagicMock()
    first_page.extract_text = MagicMock(return_value="Hello World")

    second_page = MagicMock()
    second_page.extract_text = MagicMock(return_value="")

    mock_reader = MagicMock()
    mock_reader.pages = [first_page, second_page]

    with patch(
        "src.ingestion.document_parser.PdfReader",
        return_value=mock_reader
    ):
        result = parse_pdf("mixed_pages.pdf")

    assert result["status"] == "partial_success"
    assert result["pages"][0]["status"] == "success"
    assert result["pages"][1]["status"] == "empty"

def test_parse_nonexistent_pdf():
    result = parse_pdf("nonexistent.pdf")

    assert result["status"] == "failed"
    assert result["pages"] == []
    assert result["error"] is not None


def test_parse_pdf_page_numbering():
    pages = []

    for i in range(5):
        mock_page = MagicMock()
        mock_page.extract_text = MagicMock(
            return_value=f"Content of page {i + 1}"
        )
        pages.append(mock_page)

    mock_reader = MagicMock()
    mock_reader.pages = pages

    with patch(
        "src.ingestion.document_parser.PdfReader",
        return_value=mock_reader
    ):
        result = parse_pdf("five_pages.pdf")

    assert len(result["pages"]) == 5

    assert [
        page["page_number"] for page in result["pages"]
    ] == [1, 2, 3, 4, 5]

def test_parse_pdf_strips_whitespace():
    mock_page = MagicMock()
    mock_page.extract_text = MagicMock(
        return_value="  \n Hello World \n  "
    )

    mock_reader = MagicMock()
    mock_reader.pages = [mock_page]

    with patch(
        "src.ingestion.document_parser.PdfReader",
        return_value=mock_reader
    ):
        result = parse_pdf("whitespace.pdf")

    assert result["pages"][0]["text"] == "Hello World"
    assert result["pages"][0]["status"] == "success"


# Docx testing
print("DOCS UNIT TESTING")

def test_parse_valid_docx(tmp_path):
    file_path = tmp_path / "sample.docx"

    document = Document()
    document.add_paragraph("Hello World")
    document.add_paragraph("Document Parsing Test")
    document.save(file_path)

    result = parse_docx(str(file_path))

    assert result["file_type"] == "docx"
    assert result["status"] == "success"
    assert len(result["paragraphs"]) == 2
    assert result["paragraphs"][0] == "Hello World"
    assert result["paragraphs"][1] == "Document Parsing Test"
    assert result["error"] is None



def test_parse_empty_docx(tmp_path):
    file_path = tmp_path/"empty.docx"

    document = Document()
    document.save(file_path)

    result = parse_docx(str(file_path))

    assert result["file_type"] == "docx"
    assert result["status"] == "empty"
    assert result["paragraphs"] == []
    assert result["error"] is None


def test_parse_docx_with_whitespace_paragraphs(tmp_path):
    file_path = tmp_path / "whitespace.docx"
    document = Document()
    document.add_paragraph("  ")
    document.add_paragraph("\t")
    document.add_paragraph("Hello World")
    document.save(file_path)

    result = parse_docx(str(file_path))

    assert result["status"] == "success"
    assert result["paragraphs"] == ["Hello World"]

def test_parse_corrupted_docx(tmp_path):
    file_path = tmp_path/"corrupted.docx"
    file_path.write_text("This is not a valid DOCX file")

    result = parse_docx(str(file_path))

    assert result["status"] == "failed"
    assert result["paragraphs"] == []
    assert result["error"] is not None

def test_parse_docx_with_table(tmp_path):
    file_path = tmp_path / "table_document.docx"

    document = Document()
    document.add_paragraph("Employee Details")

    table = document.add_table(rows=2, cols=2)

    table.cell(0, 0).text = "Name"
    table.cell(0, 1).text = "Department"

    table.cell(1, 0).text = "Somi"
    table.cell(1, 1).text = "Engineering"

    document.save(file_path)

    result = parse_docx(str(file_path))

    assert result["status"] == "success"
    assert result["paragraphs"] == ["Employee Details"]

    assert result["tables"] == [
        [
            ["Name", "Department"],
            ["Somi", "Engineering"]
        ]
    ]

def test_parse_docx_with_only_table(tmp_path):
    file_path = tmp_path / "only_table.docx"

    document = Document()
    table = document.add_table(rows=2, cols=2)

    table.cell(0, 0).text = "Product"
    table.cell(0, 1).text = "Price"

    table.cell(1, 0).text = "Laptop"
    table.cell(1, 1).text = "50000"

    document.save(file_path)

    result = parse_docx(str(file_path))

    assert result["status"] == "success"
    assert result["paragraphs"] == []

    assert result["tables"] == [
        [
            ["Product", "Price"],
            ["Laptop", "50000"]
        ]
    ]

# 
# TXT UNIT TESTING
def test_parse_valid_txt(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Hello World\nThis is a test.", encoding="utf-8")

    result = parse_txt(str(file_path))

    assert result["status"] == "success"
    assert result["text"] == "Hello World\nThis is a test."
    assert result["error"] is None


def test_parse_empty_txt(tmp_path):
    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    result = parse_txt(str(file_path))

    assert result["status"] == "empty"
    assert result["text"] == ""
    assert result["error"] is None


def test_parse_whitespace_txt(tmp_path):
    file_path = tmp_path / "whitespace.txt"
    file_path.write_text("   \n\t  ", encoding="utf-8")

    result = parse_txt(str(file_path))

    assert result["status"] == "empty"
    assert result["text"] == ""


def test_parse_unicode_txt(tmp_path):
    file_path = tmp_path / "unicode.txt"
    file_path.write_text("नमस्ते दुनिया! ₹ © €", encoding="utf-8")

    result = parse_txt(str(file_path))

    assert result["status"] == "success"
    assert result["text"] == "नमस्ते दुनिया! ₹ © €"


def test_parse_missing_txt():
    result = parse_txt("missing_file.txt")

    assert result["status"] == "failed"
    assert result["text"] == ""
    assert result["error"] is not None


def test_parse_invalid_utf8_txt(tmp_path):
    file_path = tmp_path / "invalid.txt"
    file_path.write_bytes(b"\xff\xfe\xfa")

    result = parse_txt(str(file_path))

    assert result["status"] == "failed"
    assert result["text"] == ""
    assert result["error"] is not None



from src.ingestion.document_parser import parse_html


def test_parse_valid_html(tmp_path):
    file_path = tmp_path / "sample.html"
    file_path.write_text(
        "<html><body><h1>AI Engineering</h1><p>Learning HTML parsing.</p></body></html>",
        encoding="utf-8"
    )

    result = parse_html(str(file_path))

    assert result["status"] == "success"
    assert "AI Engineering" in result["text"]
    assert "Learning HTML parsing." in result["text"]
    assert result["error"] is None


def test_parse_empty_html(tmp_path):
    file_path = tmp_path / "empty.html"
    file_path.write_text("", encoding="utf-8")

    result = parse_html(str(file_path))

    assert result["status"] == "empty"
    assert result["text"] == ""


def test_parse_html_with_script_and_style(tmp_path):
    file_path = tmp_path / "script.html"
    file_path.write_text(
        "<html><head><style>body {color:red;}</style></head>"
        "<body><p>Visible text</p><script>alert('hello');</script></body></html>",
        encoding="utf-8"
    )

    result = parse_html(str(file_path))

    assert result["status"] == "success"
    assert "Visible text" in result["text"]
    assert "alert" not in result["text"]
    assert "color:red" not in result["text"]


def test_parse_html_with_unicode(tmp_path):
    file_path = tmp_path / "unicode.html"
    file_path.write_text(
        "<html><body><p>नमस्ते दुनिया ₹</p></body></html>",
        encoding="utf-8"
    )

    result = parse_html(str(file_path))

    assert result["status"] == "success"
    assert "नमस्ते दुनिया ₹" in result["text"]


def test_parse_missing_html():
    result = parse_html("missing_file.html")

    assert result["status"] == "failed"
    assert result["text"] == ""
    assert result["error"] is not None


def test_parse_whitespace_html(tmp_path):
    file_path = tmp_path / "whitespace.html"
    file_path.write_text(
        "<html><body>   \n\t   </body></html>",
        encoding="utf-8"
    )

    result = parse_html(str(file_path))

    assert result["status"] == "empty"
    assert result["text"] == ""



def test_parse_valid_markdown(tmp_path):
    file_path = tmp_path / "sample.md"
    content = "# AI Engineering\n\nLearning **LLMs**."
    file_path.write_text(content, encoding="utf-8")

    result = parse_markdown(str(file_path))

    assert result["status"] == "success"
    assert "AI Engineering" in result["text"]
    assert "LLMs" in result["text"]
    assert "**LLMs**" not in result["text"]
    assert result["error"] is None


def test_parse_markdown_table(tmp_path):
    file_path = tmp_path / "table.md"
    content = (
        "| Name | Role |\n"
        "| --- | --- |\n"
        "| Somi | AI Engineer |"
    )
    file_path.write_text(content, encoding="utf-8")

    result = parse_markdown(str(file_path))

    assert result["status"] == "success"
    assert "Somi" in result["text"]
    assert "AI Engineer" in result["text"]


def test_parse_markdown_code_block(tmp_path):
    file_path = tmp_path / "code.md"
    content = "```python\nprint('Hello')\n```"
    file_path.write_text(content, encoding="utf-8")

    result = parse_markdown(str(file_path))

    assert result["status"] == "success"
    assert "print('Hello')" in result["text"]


def test_parse_markdown_list(tmp_path):
    file_path = tmp_path / "list.md"
    content = "- Python\n- PyTorch\n- Transformers"
    file_path.write_text(content, encoding="utf-8")

    result = parse_markdown(str(file_path))

    assert result["status"] == "success"
    assert "Python" in result["text"]
    assert "PyTorch" in result["text"]
    assert "Transformers" in result["text"]



# INTEGRATION TESTING
def test_parse_document_txt(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Hello world")

    result = parse_document(str(file_path))

    assert result["status"] == "success"
    assert result["file_type"] == "txt"
    assert result["text"] == "Hello world"

def test_parse_document_pdf(tmp_path, monkeypatch):
    file_path = tmp_path / "sample.pdf"

    def mock_parse_pdf(path):
        return {
            "file_type":"pdf", "status":"success"
        }
    monkeypatch.setattr(document_parser,"parse_pdf",mock_parse_pdf)

    result = parse_document(str(file_path))

    assert result["status"] == "success"
    assert result["file_type"] == "pdf"

def test_parse_document_docx(tmp_path, monkeypatch):
    file_path = tmp_path / "sample.docx"

    def mock_parse_docx(path):
        return {"file_type":"docx","status":"success"}

    monkeypatch.setattr(document_parser, "parse_docx", mock_parse_docx)

    result = parse_document(str(file_path))
    assert result["status"] == "success"
    assert result["file_type"] == "docx"

def test_parse_document_html(tmp_path, monkeypatch):
    from src.ingestion import document_parser

    file_path = tmp_path / "sample.html"

    def mock_parse_html(path):
        return {"file_type": "html", "status": "success"}

    monkeypatch.setattr(document_parser, "parse_html", mock_parse_html)

    result = parse_document(str(file_path))

    assert result["status"] == "success"
    assert result["file_type"] == "html"


def test_parse_document_markdown(tmp_path, monkeypatch):
    from src.ingestion import document_parser

    file_path = tmp_path / "sample.md"

    def mock_parse_markdown(path):
        return {"file_type": "md", "status": "success"}

    monkeypatch.setattr(document_parser, "parse_markdown", mock_parse_markdown)

    result = parse_document(str(file_path))

    assert result["status"] == "success"
    assert result["file_type"] == "md"


def test_parse_document_unsupported_format(tmp_path):
    file_path = tmp_path / "sample.xyz"
    file_path.write_text("Some content", encoding="utf-8")

    result = parse_document(str(file_path))

    assert result["status"] == "failed"
    assert "Unsupported file format" in result["error"]


def test_parse_document_uppercase_extension(tmp_path):
    file_path = tmp_path / "sample.TXT"
    file_path.write_text("Hello World", encoding="utf-8")

    result = parse_document(str(file_path))

    assert result["status"] == "success"
    assert result["file_type"] == "txt"


from src.ingestion.document_parser import parse_txt


def test_benchmark_parse_txt(benchmark, tmp_path):
    file_path = tmp_path / "benchmark.txt"

    content = (
        "This is a sample document for parser benchmarking.\n"
        * 2000
    )

    file_path.write_text(content, encoding="utf-8")

    result = benchmark(parse_txt, str(file_path))

    assert result["status"] == "success"

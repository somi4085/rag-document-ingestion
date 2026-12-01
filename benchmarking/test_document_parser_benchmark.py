from pypdf import PdfWriter
from docx import Document
from src.ingestion.document_parser import parse_pdf, parse_docx, parse_txt, parse_html, parse_markdown, parse_markdown_optimized


def test_benchmark_parse_pdf(benchmark, tmp_path):
    file_path = tmp_path /"benchmark.pdf"

    writer = PdfWriter()

    for _ in range(20):
        writer.add_blank_page(width=300,height=300)

    with open(file_path, "wb") as file:
        writer.write(file)

    result = benchmark(parse_pdf, str(file_path))
    assert result["status"] == "empty"
    assert len(result["pages"]) == 20

def test_benchmark_parse_docx(benchmark, tmp_path):
    file_path = tmp_path / "sample.docx"

    document = Document()

    for index in range(200):
        document.add_paragraph(
            f"This is benchmark paragraph number {index}."
        )

    with open(file_path,"wb") as file:
        document.save(file)

    result =  benchmark(parse_docx, str(file_path))

    assert result["status"] == "success"
    assert len(result["paragraphs"]) == 200

def test_benchmark_parse_html(benchmark, tmp_path):
    file_path = tmp_path / "benchmark.html"

    content = (
         "<html><body>"
        + "".join(
            f"<p>HTML benchmark paragraph {index}</p>"
            for index in range(2000)
        )
        + "</body></html>"
    )
    file_path.write_text(content, encoding="utf-8")
    result = benchmark(parse_html, str(file_path))
    assert result["status"] == "success"
    assert "HTML benchmark paragraph" in result["text"]


def test_benchmark_parse_markdown(benchmark, tmp_path):
    file_path = tmp_path / "benchmark.md"

    content = "".join(
        f"## Heading {index}\n\n"
        f"This is a **Markdown benchmark paragraph** {index}.\n\n"
        f"- Python\n- PyTorch\n\n"
        for index in range(1000)
    )

    file_path.write_text(content, encoding="utf-8")

    result = benchmark(parse_markdown, str(file_path))

    assert result["status"] == "success"
    assert "Markdown benchmark paragraph" in result["text"]

from src.ingestion.document_parser import parse_markdown_optimized


def test_benchmark_parse_markdown_optimized(benchmark, tmp_path):
    file_path = tmp_path / "benchmark_optimized.md"

    content = "".join(
        f"## Heading {index}\n\n"
        f"This is a **Markdown benchmark paragraph** {index}.\n\n"
        f"- Python\n- PyTorch\n\n"
        for index in range(1000)
    )

    file_path.write_text(content, encoding="utf-8")

    result = benchmark(
        parse_markdown_optimized,
        str(file_path)
    )

    assert result["status"] == "success"
    assert "Markdown benchmark paragraph" in result["text"]
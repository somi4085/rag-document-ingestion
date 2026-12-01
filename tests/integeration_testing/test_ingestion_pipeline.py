import pytest
import numpy as np
from docx import Document
from pypdf import PdfWriter
import numpy as np
import chromadb
from unittest.mock import MagicMock
from src.ingestion.document_parser import parse_document
from src.ingestion.file_discovery import discover_files
from src.ingestion.file_validator import validate_file
from src.ingestion.document_parser import parse_document
from src.cleaning.text_cleaner import clean_text
from src.metadata.metadata_manager import create_document_metadata, create_chunk_metadata
from src.chunking.text_chunker import fixed_size_chunking

from src.embeddings.embedding_generator import (
    load_embedding_model,
    generate_embeddings,
    attach_embeddings_to_chunks
)
from src.vector_store.chroma_store import (
    create_chroma_collection,
    store_chunks
)

from src.embeddings.embedding_generator import (
    load_embedding_model,
    generate_embeddings,
    attach_embeddings_to_chunks
)

def test_discovery_and_validation_pipeline(tmp_path):
    (tmp_path/"document.txt").write_text("Hello World")
    (tmp_path/"report.pdf").write_bytes( b"%PDF-1.7 sample content")

    (tmp_path/"image.png").write_text("Image content")

    discovered_files = discover_files(str(tmp_path))

    validate_results = [
        validate_file(file_record)
        for file_record in discovered_files
    ]

    valid_files = [
        result for result in validate_results
        if result["is_valid"]
    ]

    invalid_files = [
        result for result in validate_results
        if not result["is_valid"]
    ]

    assert len(discovered_files) == 3
    assert len(valid_files) == 2
    assert len(invalid_files) == 1

    assert all(
        result["reason"] is None
        for result in valid_files
    )

    assert invalid_files[0]["reason"] == "Unsupported file format"



def test_complete_ingestion_pipeline_with_parsing(tmp_path):
    raw_directory = tmp_path / "raw"
    raw_directory.mkdir()

    txt_file = raw_directory / "sample.txt"
    txt_file.write_text("Hello from TXT", encoding="utf-8")

    
    html_file = raw_directory / "sample.html"
    html_file.write_text(
        "<html><body><h1>Hello HTML</h1></body></html>",
        encoding="utf-8"
    )

   
    md_file = raw_directory / "sample.md"
    md_file.write_text("# Hello Markdown", encoding="utf-8")

    docx_file = raw_directory / "sample.docx"
    document = Document()
    document.add_paragraph("Hello DOCX")
    document.save(docx_file)

    
    pdf_file = raw_directory / "sample.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)

    with open(pdf_file, "wb") as file:
        writer.write(file)

    
    unsupported_file = raw_directory / "sample.jpg"
    unsupported_file.write_text("Image placeholder", encoding="utf-8")

    
    discovered_files = discover_files(str(raw_directory))

    assert len(discovered_files) == 6

    
    valid_files = []
    invalid_files = []

    for file_record in discovered_files:
        validation_result = validate_file(file_record)

        if validation_result["is_valid"]:
            valid_files.append(file_record)
        else:
            invalid_files.append(file_record)

    assert len(valid_files) == 5
    assert len(invalid_files) == 1

    
    parsed_results = []

    for file_record in valid_files:
        result = parse_document(file_record["file_path"])
        parsed_results.append(result)

    
    assert len(parsed_results) == 5

    results_by_type = {
        result["file_type"]: result
        for result in parsed_results
    }

    assert results_by_type["txt"]["status"] == "success"
    assert results_by_type["html"]["status"] == "success"
    assert results_by_type["md"]["status"] == "success"
    assert results_by_type["docx"]["status"] == "success"
    assert results_by_type["pdf"]["status"] == "empty"


def test_document_parsing_and_cleaning_integration(tmp_path):
    file_path = tmp_path / "sample.txt"

    file_path.write_text(
        "  Hello    World  \n\n\n  Welcome   to AI  ",
        encoding="utf-8"
    )

    parsed_result = parse_document(str(file_path))

    assert parsed_result["status"] == "success"

    cleaned_result = clean_text(parsed_result["text"])

    assert cleaned_result["text"] == "Hello World\n\nWelcome to AI"
    assert cleaned_result["is_empty"] is False

def test_empty_document_parsing_and_cleaning_integration(tmp_path):
    file_path = tmp_path / "empty.txt"

    file_path.write_text("   \n\n   \t  ", encoding="utf-8")

    parsed_result = parse_document(str(file_path))

    assert parsed_result["status"] == "empty"

    cleaned_result = clean_text(parsed_result["text"])

    assert cleaned_result["text"] == ""
    assert cleaned_result["is_empty"] is True

def test_html_parsing_and_cleaning_integration(tmp_path):
    file_path = tmp_path / "sample.html"

    file_path.write_text(
        """
        <html>
            <body>
                <h1>  Welcome    to AI  </h1>
                <p>  Document   Ingestion  </p>
                <script>alert('test')</script>
            </body>
        </html>
        """,
        encoding="utf-8"
    )

    parsed_result = parse_document(str(file_path))

    assert parsed_result["status"] == "success"

    cleaned_result = clean_text(parsed_result["text"])

    assert "Welcome to AI" in cleaned_result["text"]
    assert "Document Ingestion" in cleaned_result["text"]
    assert "alert" not in cleaned_result["text"]
    assert cleaned_result["is_empty"] is False

def test_markdown_parsing_and_cleaning_integration(tmp_path):
    file_path = tmp_path / "sample.md"

    file_path.write_text(
        """
#   Welcome    to AI

This is    a document.

-   First item
-   Second item
        """,
        encoding="utf-8"
    )

    parsed_result = parse_document(str(file_path))

    assert parsed_result["status"] == "success"

    cleaned_result = clean_text(parsed_result["text"])

    assert "Welcome to AI" in cleaned_result["text"]
    assert "This is a document." in cleaned_result["text"]
    assert "First item" in cleaned_result["text"]
    assert "Second item" in cleaned_result["text"]
    assert cleaned_result["is_empty"] is False

def test_docx_parsing_and_cleaning_integration(tmp_path):
    file_path = tmp_path / "sample.docx"

    document = Document()

    document.add_paragraph("  Welcome    to AI  ")
    document.add_paragraph("  Document   Ingestion  ")

    table = document.add_table(rows=2, cols=2)

    table.cell(0, 0).text = "  Python   "
    table.cell(0, 1).text = "  Machine Learning  "
    table.cell(1, 0).text = "  Deep   Learning  "
    table.cell(1, 1).text = "  NLP  "

    document.save(file_path)

    parsed_result = parse_document(str(file_path))

    assert parsed_result["status"] == "success"

    cleaned_paragraphs = [
        clean_text(paragraph)["text"]
        for paragraph in parsed_result["paragraphs"]
    ]

    cleaned_tables = [
        [
            clean_text(cell)["text"]
            for cell in row
        ]
        for table in parsed_result["tables"]
        for row in table
    ]

    assert cleaned_paragraphs == [
        "Welcome to AI",
        "Document Ingestion"
    ]

    assert cleaned_tables == [
        ["Python", "Machine Learning"],
        ["Deep Learning", "NLP"]
    ]

def test_pdf_parsing_and_cleaning_integration(tmp_path, monkeypatch):
    file_path = tmp_path / "sample.pdf"
    file_path.write_bytes(b"%PDF")

    
    page1 = MagicMock()
    page1.extract_text.return_value = "  First    page  "

    page2 = MagicMock()
    page2.extract_text.return_value = "   \n  "

    page3 = MagicMock()
    page3.extract_text.return_value = "  Third\tpage  "

    mock_reader = MagicMock()
    mock_reader.pages = [page1, page2, page3]

    monkeypatch.setattr(
        "src.ingestion.document_parser.PdfReader",
        lambda _: mock_reader
    )

    parsed_result = parse_document(str(file_path))

    assert parsed_result["status"] == "partial_success"
    assert len(parsed_result["pages"]) == 3

    cleaned_pages = [
        {
            "page_number": page["page_number"],
            **clean_text(page["text"]),
            "status": page["status"]
        }
        for page in parsed_result["pages"]
    ]

    assert cleaned_pages[0]["text"] == "First page"
    assert cleaned_pages[0]["page_number"] == 1
    assert cleaned_pages[0]["is_empty"] is False

    assert cleaned_pages[1]["text"] == ""
    assert cleaned_pages[1]["page_number"] == 2
    assert cleaned_pages[1]["is_empty"] is True

    assert cleaned_pages[2]["text"] == "Third page"
    assert cleaned_pages[2]["page_number"] == 3
    assert cleaned_pages[2]["is_empty"] is False



from src.cleaning.text_cleaner import clean_text
from src.deduplication.document_deduplicator import process_document_batch


def test_document_cleaning_and_deduplication_integration():
    raw_documents = [
        {
            "file_path": "document_a.txt",
            "text": "Hello   World\n\n"
        },
        {
            "file_path": "document_b.txt",
            "text": "Hello World"
        }
    ]

    cleaned_documents = []

    for document in raw_documents:
        cleaning_result = clean_text(document["text"])

        cleaned_documents.append({
            "file_path": document["file_path"],
            "text": cleaning_result["text"]
        })

    result = process_document_batch(cleaned_documents, set())

    assert len(result["unique_documents"]) == 1
    assert len(result["duplicate_documents"]) == 1
    assert len(result["invalid_documents"]) == 0

    assert (
        result["unique_documents"][0]["content_hash"]
        == result["duplicate_documents"][0]["content_hash"]
    )



def test_complete_ingestion_and_deduplication_pipeline(tmp_path):
   
    file_a = tmp_path / "document_a.txt"
    file_b = tmp_path / "document_b.txt"
    file_c = tmp_path / "unsupported.jpg"

    file_a.write_text("Hello   World\n\n", encoding="utf-8")
    file_b.write_text("Hello World", encoding="utf-8")
    file_c.write_bytes(b"fake image content")

    
    discovered_files = discover_files(str(tmp_path))

    assert len(discovered_files) == 3

    valid_documents = []
    invalid_files = []

    
    for file_record in discovered_files:
        validation_result = validate_file(file_record)

        if not validation_result["is_valid"]:
            invalid_files.append({
                "file_path": file_record["file_path"],
                "error": validation_result.get("reason", "Validation failed")
            })
            continue

        parsing_result = parse_document(file_record["file_path"])

        if parsing_result["status"] != "success":
            invalid_files.append({
                "file_path": file_record["file_path"],
                "error": parsing_result.get("error", "Parsing failed")
            })
            continue

        cleaning_result = clean_text(parsing_result["text"])

        if cleaning_result["is_empty"]:
            invalid_files.append({
                "file_path": file_record["file_path"],
                "error": "Document is empty after cleaning"
            })
            continue

        valid_documents.append({
            "file_path": file_record["file_path"],
            "text": cleaning_result["text"]
        })

   
    deduplication_result = process_document_batch(
        valid_documents,
        set()
    )

    
    assert len(valid_documents) == 2
    assert len(invalid_files) == 1

    assert len(deduplication_result["unique_documents"]) == 1
    assert len(deduplication_result["duplicate_documents"]) == 1
    assert len(deduplication_result["invalid_documents"]) == 0

    assert (
        deduplication_result["unique_documents"][0]["content_hash"]
        == deduplication_result["duplicate_documents"][0]["content_hash"]
    )


def test_document_parsing_cleaning_and_chunking_integration(tmp_path):
   
    file_path = tmp_path / "sample.txt"

    original_text = " ".join(
        f"word{i}" for i in range(250)
    )

    file_path.write_text(original_text, encoding="utf-8")

    
    parsed_result = parse_document(str(file_path))

    assert parsed_result["status"] == "success"

    extracted_text = parsed_result["text"]

    
    cleaning_result = clean_text(extracted_text)

    assert cleaning_result["is_empty"] is False

    cleaned_text = cleaning_result["text"]

    
    chunks = fixed_size_chunking(
        text=cleaned_text,
        chunk_size=100,
        overlap=20
    )

    
    assert len(chunks) == 3

    
    expected_ranges = [
        (0, 100),
        (80, 180),
        (160, 250)
    ]

    actual_ranges = [
        (chunk["start_word"], chunk["end_word"])
        for chunk in chunks
    ]

    assert actual_ranges == expected_ranges

    
    assert len(chunks[0]["text"].split()) == 100
    assert len(chunks[1]["text"].split()) == 100
    assert len(chunks[2]["text"].split()) == 90

   
    first_chunk_words = chunks[0]["text"].split()
    second_chunk_words = chunks[1]["text"].split()

    assert first_chunk_words[-20:] == second_chunk_words[:20]




def test_document_metadata_with_chunking():
    file_record = {
        "file_name": "sample.txt",
        "file_path": "data/sample.txt",
        "extension": ".txt",
        "file_size": 1024
    }

    text = " ".join(["Python"] * 250)

    chunks = fixed_size_chunking(
        text=text,
        chunk_size=100,
        overlap=20
    )

    document_metadata = create_document_metadata(
        file_record=file_record,
        total_chunks=len(chunks)
    )

    assert document_metadata["total_chunks"] == len(chunks)
    assert document_metadata["document_id"]
    assert len(chunks) == 3

    for chunk in chunks:
        assert chunk["chunk_id"] >= 0
        assert chunk["text"]





def test_document_and_chunk_metadata_integration():
    file_record = {
        "file_name": "sample.txt",
        "file_path": "data/sample.txt",
        "extension": ".txt",
        "file_size": 1024
    }

    text = " ".join(["Python"] * 250)

    chunks = fixed_size_chunking(
        text=text,
        chunk_size=100,
        overlap=20
    )

    document_metadata = create_document_metadata(
        file_record=file_record,
        total_chunks=len(chunks)
    )

    chunk_metadata_list = []

    for chunk in chunks:
        chunk_metadata = create_chunk_metadata(
            chunk=chunk,
            document_id=document_metadata["document_id"]
        )

        chunk_metadata_list.append(chunk_metadata)

    
    assert document_metadata["total_chunks"] == len(chunks)

    
    assert len(chunk_metadata_list) == len(chunks)

    
    for metadata in chunk_metadata_list:
        assert metadata["document_id"] == document_metadata["document_id"]

    
    chunk_ids = [
        metadata["chunk_id"]
        for metadata in chunk_metadata_list
    ]

    assert len(chunk_ids) == len(set(chunk_ids))

    
    assert chunk_metadata_list[0]["start_word"] == 0
    assert chunk_metadata_list[1]["start_word"] == 80
    assert chunk_metadata_list[2]["start_word"] == 160

    assert chunk_metadata_list[0]["chunk_size"] == 100
    assert chunk_metadata_list[1]["chunk_size"] == 100
    assert chunk_metadata_list[2]["chunk_size"] == 90




def test_invalid_chunk_metadata_integration():
    file_record = {
        "file_name": "sample.txt",
        "file_path": "data/sample.txt",
        "extension": ".txt",
        "file_size": 1024
    }

    text = " ".join(["Python"] * 250)

    chunks = fixed_size_chunking(
        text=text,
        chunk_size=100,
        overlap=20
    )

    document_metadata = create_document_metadata(
        file_record=file_record,
        total_chunks=len(chunks)
    )

    invalid_chunk = chunks[0].copy()
    invalid_chunk["chunk_id"] = -1

    with pytest.raises(
        ValueError,
        match="Chunk ID cannot be negative"
    ):
        create_chunk_metadata(
            chunk=invalid_chunk,
            document_id=document_metadata["document_id"]
        )





def test_empty_document_embedding_integration():

    document_text = ""

    chunks = fixed_size_chunking(
        text=document_text,
        chunk_size=10,
        overlap=2
    )

    assert chunks == []

    with pytest.raises(
        ValueError,
        match="Texts list cannot be empty"
    ):
        generate_embeddings(
            model=None,
            texts=[]
        )




def test_embedding_to_chroma_storage_integration(tmp_path):

    document_text = (
        "Artificial intelligence enables machines to learn from data. "
        "Machine learning is a subset of artificial intelligence. "
        "Deep learning uses neural networks to learn complex patterns."
    )

    file_record = {
        "file_name": "sample_document.txt",
        "file_path": "sample_document.txt",
        "extension": ".txt",
        "file_size": len(document_text.encode("utf-8"))
    }

    chunks = fixed_size_chunking(
        text=document_text,
        chunk_size=10,
        overlap=2
    )

    assert len(chunks) > 0

    document_metadata = create_document_metadata(
        file_record,
        total_chunks=len(chunks)
    )

    document_id = document_metadata["document_id"]

    enriched_chunks = []

    for chunk in chunks:

        chunk_metadata = create_chunk_metadata(
            chunk,
            document_id
        )

        enriched_chunk = {
            **chunk,
            **chunk_metadata
        }

        enriched_chunks.append(enriched_chunk)

    model = load_embedding_model()

    texts = [
        chunk["text"]
        for chunk in enriched_chunks
    ]

    embeddings = generate_embeddings(
        model,
        texts
    )

    
    chunks_with_embeddings = attach_embeddings_to_chunks(
        enriched_chunks,
        embeddings
    )

    assert len(chunks_with_embeddings) == len(chunks)

    
    client = chromadb.PersistentClient(
        path=str(tmp_path)
    )

    
    collection = create_chroma_collection(client)

    
    stored_count = store_chunks(
        collection,
        chunks_with_embeddings
    )

    assert stored_count == len(chunks)

    
    stored_records = collection.get(
        include=["documents", "metadatas", "embeddings"]
    )

    
    assert len(stored_records["ids"]) == len(chunks)

    assert len(stored_records["documents"]) == len(chunks)

    assert len(stored_records["metadatas"]) == len(chunks)

    assert stored_records["embeddings"].shape == (
        len(chunks),
        384
    )

    assert np.isfinite(stored_records["embeddings"]).all()

    
    for index, chunk in enumerate(chunks_with_embeddings):

        expected_id = (
            f"{chunk['document_id']}_{chunk['chunk_id']}"
        )

        assert expected_id in stored_records["ids"]

        stored_index = stored_records["ids"].index(expected_id)

        assert (
            stored_records["documents"][stored_index]
            == chunk["text"]
        )

        metadata = stored_records["metadatas"][stored_index]

        assert metadata["document_id"] == document_id

        assert metadata["chunk_id"] == chunk["chunk_id"]

        assert len(
            stored_records["embeddings"][stored_index]
        ) == 384

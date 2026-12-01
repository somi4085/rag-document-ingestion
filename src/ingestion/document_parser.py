import markdown
from pathlib import Path
from pypdf import PdfReader
from docx import Document
from bs4 import BeautifulSoup
from html.parser import HTMLParser

MARKDOWN_CONVERTER = markdown.Markdown(
    extensions=["tables", "fenced_code"]
)

class MarkdownHTMLParser(HTMLParser):

    BLOCK_TAGS = {
        "p", "div", "h1", "h2", "h3",
        "h4", "h5", "h6", "li",
        "tr", "table", "pre", "blockquote"
    }

    def __init__(self):
        super().__init__()
        self.text_parts = []

    def handle_starttag(self, tag, attrs):
        if tag in self.BLOCK_TAGS:
            self.text_parts.append("\n")

        if tag == "br":
            self.text_parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.BLOCK_TAGS:
            self.text_parts.append("\n")

        if tag == "td":
            self.text_parts.append(" | ")

    def handle_data(self, data):
        self.text_parts.append(data)

    def get_text(self):
        extracted_text = "".join(self.text_parts)

        lines = [
            line.strip()
            for line in extracted_text.splitlines()
            if line.strip()
        ]

        return "\n".join(lines)

def parse_pdf(file_path: str) -> dict:
    file_path = Path(file_path)

    result = {
        "file_path": str(file_path),
        "file_type": "pdf",
        "status": "failed",
        "pages": [],
        "error":None
    }

    try:
        reader = PdfReader(str(file_path))

        for page_index, page in enumerate(reader.pages):
            page_number = page_index + 1

            try:
                extracted_text = page.extract_text()

                if extracted_text is None or not extracted_text.strip():
                    page_result = {
                        "page_number": page_number,
                        "text": "",
                        "status":"empty",
                        "error":None
                    }
                else:
                    page_result = {
                        "page_number":page_number,
                        "text":extracted_text.strip(),
                        "status": "success",
                        "error":None
                    }
            except Exception as error:
                page_result = {
                    "page_number": page_number,
                    "text":"",
                    "status":"failed",
                    "error":str(error)
                }

            result["pages"].append(page_result)

        page_statuses = [
            page["status"] for page in result["pages"]
        ]

        if page_statuses and all(
    status == "success" for status in page_statuses
    ):
            
            
            
            result["status"] = "success"

        elif any(
            status == "success" for status in page_statuses
        ):
            result["status"] = "partial_success"

        elif page_statuses and all(
            status == "empty" for status in page_statuses
        ):
            result["status"] = "empty"

        elif page_statuses:
            result["status"] = "failed"

        else:
            result["status"] = "empty"
    except Exception as error:
                result["error"] = str(error)
    return result

def parse_docx(file_path: str) -> dict:
    file_path = Path(file_path)

    result = {
    "file_path": str(file_path),
    "file_type": "docx",
    "status": "failed",
    "paragraphs": [],
    "tables": [],
    "error": None
}

    try:
         
         
        document = Document(str(file_path))

        for paragraph in document.paragraphs:
              text = paragraph.text.strip()
              
              if text:
                  result["paragraphs"].append(text)

        for table in document.tables:
            
            table_data = []

            for row in table.rows:
                row_data = []

                for cell in row.cells:
                    row_data.append(cell.text.strip())
                table_data.append(row_data)
            result["tables"].append(table_data)

                  
        if result["paragraphs"] or result["tables"]:
             result["status"] = "success"
        else:
             result["status"] = "empty"
    except Exception as error:
        result["error"] = str(error)

    return result




# TXT Parsing
def parse_txt(file_path: str) -> dict:
    result = {
        "file_path": str(file_path),
        "file_type": "txt",
        "status": "failed",
        "text": "",
        "error": None
    }

    try:
        with open(file_path,"r",encoding="utf-8") as file:
            extracted_text = file.read()
        result["text"] = extracted_text.strip()

        if result["text"]:
            result["status"] = "success"
        else:
            result["status"] = "empty"

    except Exception as error:
        result["error"] = str(error)

    return result


# HTML parse

def parse_html(file_path: str) -> dict:
    file_path = Path(file_path)

    result = {
        "file_path": str(file_path),
        "file_type": "html",
        "status": "failed",
        "text": "",
        "error": None
    }

    try:
        with open(file_path,"r",encoding="utf-8") as file:
            html_content = file.read()

        soup = BeautifulSoup(html_content,"html.parser")

        for tag in soup(["script","style"]):
            tag.decompose()
        extracted_text = soup.get_text(separator="\n", strip=True)
        result["text"] = extracted_text

        if extracted_text:
            result["status"] = "success"
        else:
            result["status"] = "empty"

    except Exception as error:
        result["error"] = str(error)

    return result

def parse_markdown(file_path: str) -> dict:
    file_path =  Path(file_path)

    result = {
        "file_path": str(file_path),
        "file_type": "md",
        "status": "failed",
        "text": "",
        "error": None
    }

    try:
        with open(file_path,"r", encoding="utf-8") as file:
            markdown_content = file.read()

        html_content = markdown.markdown(
        markdown_content,
        extensions=["tables", "fenced_code"]
        )

        soup = BeautifulSoup(html_content, "html.parser")
        extracted_text = soup.get_text(separator="\n",strip=True)

        result["text"] = extracted_text

        if extracted_text:
            result["status"] = "success"
        else:
            result["status"] = "empty"
    except Exception as error:
        result["error"] = str(error)
    return result


def parse_document(file_path: str) ->dict:
    file_path = Path(file_path)
    extension = file_path.suffix.lower()
    parses = {
        ".pdf":parse_pdf,
        ".docx":parse_docx,
        ".txt":parse_txt,
        ".html":parse_html,
        ".md":parse_markdown
    }
    parser = parses.get(extension)

    if parser is None:
        return{
            "file_path":str(file_path),
            "file_type":extension,
            "status":"failed",
            "error":  f"Unsupported file format: {extension}"
        }

    return parser(str(file_path))


def parse_markdown_optimized(file_path: str) -> dict:
    file_path = Path(file_path)

    result = {
        "file_path": str(file_path),
        "file_type": "md",
        "status": "failed",
        "text": "",
        "error": None
    }

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            markdown_content = file.read()

        html_content = MARKDOWN_CONVERTER.convert(
            markdown_content
        )

        html_parser = MarkdownHTMLParser()
        html_parser.feed(html_content)

        extracted_text = html_parser.get_text()

        result["text"] = extracted_text

        if extracted_text:
            result["status"] = "success"
        else:
            result["status"] = "empty"

    except Exception as error:
        result["error"] = str(error)

    return result

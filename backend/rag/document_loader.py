
from pathlib import Path

from pypdf import PdfReader


def load_pdf(file_path):
    """
    Load a PDF document and extract text from each page.

    Args:
        file_path: Path to the PDF document.

    Returns:
        A dictionary containing document metadata and extracted pages.
    """

    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("The provided file must be a PDF.")

    reader = PdfReader(str(pdf_path))

    document = {
        "file_name": pdf_path.name,
        "file_path": str(pdf_path),
        "total_pages": len(reader.pages),
        "metadata": {
            "title": reader.metadata.title if reader.metadata else None,
            "author": reader.metadata.author if reader.metadata else None,
            "subject": reader.metadata.subject if reader.metadata else None,
        },
        "pages": []
    }

    for page_number, page in enumerate(reader.pages, start=1):
        extracted_text = page.extract_text() or ""

        document["pages"].append({
            "page_number": page_number,
            "text": extracted_text.strip()
        })

    return document

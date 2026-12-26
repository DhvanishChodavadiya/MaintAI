
from backend.rag.document_loader import load_pdf
from backend.rag.text_splitter import split_document_into_chunks


PDF_PATH = (
    "data/documents/maintenance_manuals/"
    "PreventiveMaintenanceList_2021updated.pdf"
)


def main():

    document = load_pdf(PDF_PATH)

    chunks = split_document_into_chunks(
        document,
        chunk_size=500,
        chunk_overlap=50
    )

    print("\nMaintAI - Text Splitter")
    print("=" * 60)

    print(f"Original pages: {document['total_pages']}")
    print(f"Total chunks: {len(chunks)}")

    for chunk in chunks:

        print("\n" + "-" * 60)
        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"Section: {chunk['section']}")
        print(f"Page: {chunk['page_number']}")
        print(f"Characters: {len(chunk['text'])}")
        print(f"Text:\n{chunk['text']}")


def test_long_section():

    sample_document = {
        "file_name": "sample_manual.pdf",
        "total_pages": 1,
        "pages": [
            {
                "page_number": 1,
                "text": (
                    "MECHANICAL SYSTEM\n"
                    + "\n".join(
                        f"Inspection task number {i}: "
                        "Check machine components carefully."
                        for i in range(1, 21)
                    )
                )
            }
        ]
    }

    chunks = split_document_into_chunks(
        sample_document,
        chunk_size=150,
        chunk_overlap=70
    )

    print("\nLong Section Test")
    print("=" * 50)

    print(f"Generated chunks: {len(chunks)}")

    for chunk in chunks:
        print(
            f"Chunk {chunk['chunk_id']}: "
            f"{len(chunk['text'])} characters"
        )
        print(chunk["text"])
        print()

    assert len(chunks) > 1

    assert all(
        len(chunk["text"]) <= 150
        for chunk in chunks
    )

    assert all(
        chunk["section"] == "Mechanical System"
        for chunk in chunks
    )

    print("Long section test passed!")



if __name__ == "__main__":
    main()
    test_long_section()

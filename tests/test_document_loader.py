
from backend.rag.document_loader import load_pdf


PDF_PATH = "data/documents/maintenance_manuals/PreventiveMaintenanceList_2021updated.pdf"


def main():
    document = load_pdf(PDF_PATH)

    print("\nMaintAI - PDF Document Loader")
    print("=" * 50)

    print(f"File name: {document['file_name']}")
    print(f"Total pages: {document['total_pages']}")
    print(f"Metadata: {document['metadata']}")

    for page in document["pages"]:
        print(f"\nPage {page['page_number']}")
        print("-" * 50)

        print(page["text"])

        if not page["text"]:
            print("No extractable text found on this page.")


if __name__ == "__main__":
    main()

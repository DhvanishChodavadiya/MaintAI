
SECTION_HEADERS = {
    "MECHANICAL SYSTEM",
    "LUBRICATION SYSTEM",
    "ENCLOSURE/SAFETY:",
    "ELECTRICAL SYSTEM",
    "COOLANT SYSTEM",
    "AIR & LUBRICATION SYSTEM",
    "PROBE SYSTEM:"
}



def split_document_into_chunks(
    document,
    chunk_size=500,
    chunk_overlap=50
):
    """
    Split extracted PDF text into section-aware chunks.

    Keeps complete lines together whenever possible
    and preserves document metadata.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative and smaller than chunk_size."
        )

    chunks = []

    for page in document["pages"]:

        current_section = "General"
        section_lines = []

        def save_section():

            if not section_lines:
                return

            lines = section_lines.copy()
            current_lines = []

            def save_chunk(chunk_lines):

                chunk_text = "\n".join(chunk_lines).strip()

                if not chunk_text:
                    return

                chunks.append({
                    "chunk_id": len(chunks) + 1,
                    "file_name": document["file_name"],
                    "page_number": page["page_number"],
                    "section": current_section,
                    "text": chunk_text
                })

            for line in lines:

                # Keep a complete line together whenever possible.
                if (
                    current_lines
                    and len("\n".join(current_lines + [line])) > chunk_size
                ):

                    save_chunk(current_lines)

                    # Retain previous lines as overlap.
                    overlap_lines = []
                    overlap_length = 0

                    for previous_line in reversed(current_lines):

                        required_length = (
                            len(previous_line)
                            + (1 if overlap_lines else 0)
                        )

                        if overlap_length + required_length > chunk_overlap:
                            break

                        overlap_lines.insert(0, previous_line)
                        overlap_length += required_length

                    current_lines = overlap_lines

                current_lines.append(line)

            if current_lines:
                save_chunk(current_lines)

        for line in page["text"].splitlines():

            cleaned_line = line.strip()

            if not cleaned_line:
                continue

            if cleaned_line.upper() in SECTION_HEADERS:

                save_section()

                current_section = cleaned_line.rstrip(":").title()
                section_lines = []

            else:
                section_lines.append(cleaned_line)

        save_section()

    return chunks

from pathlib import Path
import fitz


def parse_document(file_path: Path):

    extension = file_path.suffix.lower()

    if extension == ".pdf":

        pdf = fitz.open(file_path)

        try:
            text = "\n".join(
                page.get_text() for page in pdf
            )
        finally:
            pdf.close()

    elif extension == ".txt":

        text = file_path.read_text(encoding="utf-8")

    else:
        raise ValueError("Unsupported file format.")

    if not text.strip():
        raise ValueError("No readable text found in document.")

    return text

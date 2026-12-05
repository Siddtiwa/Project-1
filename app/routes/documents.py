import uuid
import fitz

from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.config import UPLOAD_DIR
from app.services.ingestion import ingest_document


router = APIRouter()

ALLOWED_EXTENSIONS = {".pdf", ".txt"}
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB
CHUNK_SIZE = 1024 * 1024  # 1 MB


def validate_uploaded_file(file_path: Path, extension: str):
    """Validate the actual file content, not just its extension."""

    if extension == ".pdf":
        # Check PDF signature.
        with file_path.open("rb") as f:
            signature = f.read(5)

        if signature != b"%PDF-":
            raise ValueError("Invalid PDF file.")

        # Check that the PDF can actually be opened.
        try:
            with fitz.open(file_path) as document:
                if document.needs_pass:
                    raise ValueError(
                        "Password-protected PDFs are not supported."
                    )

                if document.page_count == 0:
                    raise ValueError("The PDF contains no pages.")

        except fitz.FileDataError:
            raise ValueError("The uploaded PDF is corrupted or invalid.")

    elif extension == ".txt":
        # Ensure the text file uses UTF-8 encoding.
        try:
            file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raise ValueError(
                "TXT files must use UTF-8 encoding."
            )


@router.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):

    original_filename = file.filename or ""
    extension = Path(original_filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported."
        )

    saved_filename = f"{uuid.uuid4()}{extension}"
    file_path = UPLOAD_DIR / saved_filename

    try:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

        total_size = 0

        # Save in chunks so uploads cannot exceed the configured limit.
        with file_path.open("wb") as buffer:
            while True:
                chunk = await file.read(CHUNK_SIZE)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File size exceeds the 20 MB limit."
                    )

                buffer.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        # Validate actual content.
        validate_uploaded_file(file_path, extension)

        result = ingest_document(
            file_path,
            original_filename
        )

        return {
            "message": "Document uploaded and indexed successfully.",
            "filename": original_filename,
            "saved_filename": saved_filename,
            **result
        }

    except HTTPException:
        if file_path.exists():
            file_path.unlink()
        raise

    except ValueError as e:
        if file_path.exists():
            file_path.unlink()

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception:
        if file_path.exists():
            file_path.unlink()

        raise HTTPException(
            status_code=500,
            detail="Document ingestion failed."
        )

    finally:
        await file.close()

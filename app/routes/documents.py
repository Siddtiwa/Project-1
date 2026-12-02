import shutil
import uuid
import fitz

from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.config import UPLOAD_DIR
from app.services.ingestion import ingest_document

router = APIRouter()

@router.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):

    allowed_extensions = {".pdf", ".txt"}

    original_filename = file.filename or ""
    extension = Path(original_filename).suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported."
        )

    saved_filename = f"{uuid.uuid4()}{extension}"
    file_path = UPLOAD_DIR / saved_filename

    try:

        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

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

    except (ValueError, fitz.FileDataError) as e:

        if file_path.exists():
            file_path.unlink()

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:

        if file_path.exists():
            file_path.unlink()

        raise HTTPException(
            status_code=500,
            detail="Document ingestion failed."
        ) from e

    finally:
        await file.close()

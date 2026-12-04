import uuid
import logging
from pathlib import Path

from app.services.parser import parse_document
from app.services.chunker import split_into_chunks
from app.core.embeddings import embedding_model
from app.core.vector_store import collection

logger = logging.getLogger(__name__)


def ingest_document(file_path: Path, original_filename: str):

    document_id = str(uuid.uuid4())

    # 1. Parse document into structured pages
    pages = parse_document(file_path)

    if not pages:
        raise ValueError("No readable content found in document.")

    # 2. Generate structure-aware chunks
    chunk_records = split_into_chunks(pages)

    if not chunk_records:
        raise ValueError("No chunks generated.")

    chunks = [
        record["text"]
        for record in chunk_records
    ]

    logger.info(
        "Generated %s chunks from %s pages.",
        len(chunks),
        len(pages),
    )

    # 3. Prepare ChromaDB metadata
    metadatas = []

    for record in chunk_records:
        metadatas.append({
            "document_id": document_id,
            "filename": original_filename,
            "page_start": record["page_start"],
            "page_end": record["page_end"],
            "heading": record["heading"] or "",
            "chunk_index": record["chunk_index"],
        })

    # 4. Generate embeddings
    # BGE-small-en-v1.5 does not require a passage prefix.
    embeddings = embedding_model.encode(
        chunks,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    # 5. Prepare ChromaDB records
    chunk_ids = [
        f"{document_id}_{i}"
        for i in range(len(chunks))
    ]

    # 6. Store in ChromaDB
    collection.add(
        ids=chunk_ids,
        embeddings=embeddings.tolist(),
        documents=chunks,
        metadatas=metadatas,
    )

    logger.info(
        "Successfully ingested document %s with %s chunks.",
        original_filename,
        len(chunks),
    )

    return {
        "document_id": document_id,
        "total_pages": len(pages),
        "total_chunks": len(chunks),
    }

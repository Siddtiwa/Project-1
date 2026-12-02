
import uuid
from pathlib import Path

from app.services.parser import parse_document
from app.services.chunker import split_into_chunks
from app.core.embeddings import embedding_model
from app.core.vector_store import collection


def ingest_document(file_path: Path, original_filename: str):

    document_id = str(uuid.uuid4())

    # 1. Parse document
    text = parse_document(file_path)

    # 2. Chunk document
    chunks = split_into_chunks(text)

    if not chunks:
        raise ValueError("No chunks generated.")

    # 3. Generate embeddings
    embeddings = embedding_model.encode(
        chunks,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # 4. Prepare ChromaDB records
    chunk_ids = [
        f"{document_id}_{i}" for i in range(len(chunks))
    ]

    metadatas = [
        {
            "document_id": document_id,
            "filename": original_filename,
            "chunk_index": i
        }
        for i in range(len(chunks))
    ]

    # 5. Store in ChromaDB
    collection.add(
        ids=chunk_ids,
        embeddings=embeddings.tolist(),
        documents=chunks,
        metadatas=metadatas
    )

    return {
        "document_id": document_id,
        "total_chunks": len(chunks)
    }

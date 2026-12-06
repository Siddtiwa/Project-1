import chromadb
from app.config import CHROMA_DIR

chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)

collection = chroma_client.get_or_create_collection(
    name="documents_bge",
    metadata={"hnsw:space": "cosine"}
)


def clear_collection(batch_size: int = 1000) -> int:
    """Delete all records from the collection in batches."""
    deleted_count = 0

    while True:
        result = collection.get(limit=batch_size, include=["metadatas"])
        ids = result.get("ids", [])
        if not ids:
            break

        collection.delete(ids=ids)
        deleted_count += len(ids)

    return deleted_count

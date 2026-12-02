
from app.core.embeddings import embedding_model
from app.core.vector_store import collection


def retrieve_documents(question: str, top_k: int = 5):

    total_chunks = collection.count()

    if total_chunks == 0:
        raise ValueError("No documents have been uploaded.")

    query_embedding = embedding_model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_chunks),
        include=["documents", "metadatas", "distances"]
    )

    return results

from fastapi import FastAPI

from app.routes import documents, query
from app.core.vector_store import collection

app = FastAPI(
    title="RAG API",
    description="A document-based question answering system",
    version="1.0.0"
)

# Register API routes
app.include_router(documents.router)
app.include_router(query.router)


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "message": "RAG API is running",
        "total_chunks": collection.count()
    }

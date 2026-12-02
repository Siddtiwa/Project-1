from fastapi import APIRouter, HTTPException

from app.schemas.query import QueryRequest
from app.services.retrieval import retrieve_documents
from app.services.generation import generate_answer

router = APIRouter()


@router.post("/query")
def query_documents(request: QueryRequest):

    try:

        # 1. Retrieve relevant documents
        results = retrieve_documents(
            request.question,
            request.top_k
        )

        retrieved_documents = results["documents"][0]
        retrieved_metadata = results["metadatas"][0]
        retrieved_distances = results["distances"][0]

        if not retrieved_documents:
            raise HTTPException(
                status_code=404,
                detail="No relevant documents found."
            )

        # 2. Prepare context
        context = "\n\n".join(
            f"Context {i+1}:\n{document}"
            for i, document in enumerate(retrieved_documents)
        )

        # 3. Generate answer
        answer = generate_answer(
            request.question,
            context
        )

        # 4. Prepare sources
        sources = []

        for metadata, distance in zip(
            retrieved_metadata,
            retrieved_distances
        ):
            sources.append({
                "filename": metadata["filename"],
                "chunk_index": metadata["chunk_index"],
                "distance": distance
            })

        return {
            "question": request.question,
            "answer": answer,
            "sources": sources
        }

    except HTTPException:
        raise

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail="Query processing failed."
        ) from e

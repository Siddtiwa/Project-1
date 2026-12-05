import logging

from fastapi import APIRouter, HTTPException

from app.schemas.query import QueryRequest
from app.services.retrieval import retrieve_documents
from app.services.generation import (
    generate_answer,
    generate_retrieval_queries,
)


logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/query")
def query_documents(request: QueryRequest):

    try:
        # 1. Convert conversation history to dictionaries.
        chat_history = [
            message.model_dump()
            for message in request.chat_history
        ]

        # 2. Generate two standalone retrieval queries.
        retrieval_queries = generate_retrieval_queries(
            request.question,
            chat_history,
        )

        retrieval_question = retrieval_queries[0]

        print("\n" + "=" * 60)
        print("ORIGINAL QUESTION:", request.question)
        print("RETRIEVAL QUERIES:", retrieval_queries)
        print("CHAT HISTORY:", chat_history)
        print("=" * 60)

        logger.info("Original question: %s", request.question)
        logger.info("Retrieval queries: %s", retrieval_queries)

        # 3. Retrieve using both queries.
        results = retrieve_documents(
            retrieval_queries,
            request.top_k,
        )

        retrieved_documents = results["documents"][0]
        retrieved_metadata = results["metadatas"][0]
        dense_distances = results["distances"][0]
        rrf_scores = results["rrf_scores"][0]
        reranker_scores = results["reranker_scores"][0]

        if not retrieved_documents:
            return {
        "question": request.question,
        "retrieval_question": retrieval_question,
        "retrieval_queries": retrieval_queries,
        "answer": (
            "I couldn't find sufficiently relevant information "
            "in the uploaded documents to answer this question."
        ),
        "sources": [],
        }

        # 4. Prepare context.
        context = "\n\n".join(
            f"Context {i + 1}:\n{document}"
            for i, document in enumerate(retrieved_documents)
        )

        # 5. Generate conversational answer.
        answer = generate_answer(
            request.question,
            context,
            chat_history,
        )

        # 6. Prepare sources.
        sources = []

        for metadata, distance, rrf_score, reranker_score in zip(
            retrieved_metadata,
            dense_distances,
            rrf_scores,
            reranker_scores,
        ):
            sources.append({
                "filename": metadata["filename"],
                "chunk_index": metadata["chunk_index"],
                "dense_distance": distance,
                "rrf_score": rrf_score,
                "reranker_score": reranker_score,
            })

        return {
            "question": request.question,
            "retrieval_question": retrieval_question,
            "retrieval_queries": retrieval_queries,
            "answer": answer,
            "sources": sources,
        }

    except HTTPException:
        raise

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e),
        )

    except Exception:
        logger.exception("Unexpected error in /query endpoint")

        raise HTTPException(
            status_code=500,
            detail="Query processing failed. Check server logs.",
        )

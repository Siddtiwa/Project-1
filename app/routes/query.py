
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

ABSTENTION_MESSAGE = (
    "I couldn't find sufficiently relevant information "
    "in the uploaded documents to answer this question."
)


@router.post("/query")
def query_documents(request: QueryRequest):

    try:
        # 1. Convert conversation history to dictionaries.
        chat_history = [
            message.model_dump()
            for message in request.chat_history
        ]

        # 2. Generate standalone retrieval queries.
        retrieval_queries = generate_retrieval_queries(
            request.question,
            chat_history,
        )

        if not retrieval_queries:
            raise ValueError("No retrieval queries were generated.")

        retrieval_question = retrieval_queries[0]

        logger.info("Original question: %s", request.question)
        logger.info("Retrieval queries: %s", retrieval_queries)

        # 3. Retrieve documents.
        results = retrieve_documents(
            retrieval_queries,
            request.top_k,
        )

        retrieved_documents = results["documents"][0]
        retrieved_metadata = results["metadatas"][0]
        dense_distances = results["distances"][0]
        rrf_scores = results["rrf_scores"][0]
        reranker_scores = results["reranker_scores"][0]

        # 4. Validate evidence.
        # Documents have already been ranked by the retrieval pipeline.
        # Do not reject documents solely because their reranker score is negative.

        evidence = []

        for document, metadata, distance, rrf_score, reranker_score in zip(
            retrieved_documents,
            retrieved_metadata,
            dense_distances,
            rrf_scores,
            reranker_scores,
        ):

            if not document or not document.strip():
                continue

            evidence.append({
                "document": document,
                "metadata": metadata,
                "distance": distance,
                "rrf_score": rrf_score,
                "reranker_score": reranker_score,
            })

        # 5. Log evidence gate diagnostics.
        best_evidence_score = max(
            (
                item["reranker_score"]
                for item in evidence
            ),
            default=None,
        )

        logger.info(
            "Evidence gate: retrieved=%s, usable=%s, best_score=%s",
            len(retrieved_documents),
            len(evidence),
            best_evidence_score,
        )

        print("\n" + "=" * 60)
        print("EVIDENCE GATE DEBUG")
        print("Evidence filtering: non-empty documents only")
        print("Retrieved documents:", len(retrieved_documents))
        print("Usable evidence:", len(evidence))

        for item in evidence:
            print(
                "Score:", item["reranker_score"],
                "| Chunk:", item["metadata"].get("chunk_index"),
                "| Length:", len(item["document"]),
            )

        print("=" * 60)

        # 6. Abstain if no usable evidence exists.
        if not evidence:

            logger.warning(
                "Abstaining: no usable evidence was retrieved."
            )

            return {
                "question": request.question,
                "retrieval_question": retrieval_question,
                "retrieval_queries": retrieval_queries,
                "answer": ABSTENTION_MESSAGE,
                "sources": [],
            }

        # 7. Build context from accepted evidence only.
        context = "\n\n".join(
            f"Context {i + 1}:\n{item['document']}"
            for i, item in enumerate(evidence)
        )

        # 8. Generate answer.
        answer = generate_answer(
            request.question,
            context,
            chat_history,
        )

        # 9. Prepare source metadata.
        sources = []

        for item in evidence:
            metadata = item["metadata"]

            sources.append({
                "document": metadata.get("source", "Unknown"),
                "chunk_index": metadata.get("chunk_index"),
                "reranker_score": item["reranker_score"],
            })

        return {
            "question": request.question,
            "retrieval_question": retrieval_question,
            "retrieval_queries": retrieval_queries,
            "answer": answer,
            "sources": sources,
        }

    except Exception as e:
        logger.exception("Query processing failed: %s", str(e))

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your query.",
        )

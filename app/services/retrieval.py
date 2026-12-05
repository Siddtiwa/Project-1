import logging
import re

from rank_bm25 import BM25Okapi

from app.core.embeddings import embedding_model
from app.core.vector_store import collection
from app.core.reranker import rerank_documents

logger = logging.getLogger(__name__)

RRF_K = 60
CANDIDATE_MULTIPLIER = 3
MIN_CANDIDATES = 30

RERANK_CANDIDATE_MULTIPLIER = 3
MIN_RERANK_CANDIDATES = 30
MIN_RERANKER_SCORE = 0.0  # Preliminary threshold; requires evaluation.


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def normalize_chunk(text: str) -> str:
    """
    Normalize whitespace for duplicate chunk detection.
    """
    return re.sub(r"\s+", " ", (text or "")).strip()


def retrieve_documents(
    question: str | list[str],
    top_k: int = 10,
):

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    # 1. Normalize single and multiple queries.
    queries = [question] if isinstance(question, str) else question

    queries = list(dict.fromkeys(
        q.strip() for q in queries if q and q.strip()
    ))

    if not queries:
        raise ValueError("At least one valid query is required.")

    # 2. Load indexed documents.
    stored = collection.get(
        include=["documents", "metadatas"]
    )

    ids = stored["ids"]
    documents = stored["documents"]
    metadatas = stored["metadatas"]

    total_chunks = len(documents)

    if total_chunks == 0:
        raise ValueError("No documents have been uploaded.")

    document_map = dict(zip(ids, documents))
    metadata_map = dict(zip(ids, metadatas))

    candidate_k = min(
        max(top_k * CANDIDATE_MULTIPLIER, MIN_CANDIDATES),
        total_chunks,
    )

    # 3. Build BM25 index.
    tokenized_corpus = [
        tokenize(document or "")
        for document in documents
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    dense_rank = {}
    bm25_rank = {}
    dense_distance_map = {}
    rrf_scores = {}

    # 4. Retrieve using dense search and BM25 for every query.
    for query_number, query in enumerate(queries, start=1):

        logger.info(
            "Retrieval query %s/%s: %s",
            query_number,
            len(queries),
            query,
        )

        # Dense retrieval.
        query_embedding = embedding_model.encode(
            query,
            normalize_embeddings=True,
        ).tolist()

        dense_results = collection.query(
            query_embeddings=[query_embedding],
            n_results=candidate_k,
            include=["documents", "metadatas", "distances"],
        )

        dense_ids = dense_results["ids"][0]
        dense_distances = dense_results["distances"][0]

        current_dense_rank = {
            chunk_id: rank
            for rank, chunk_id in enumerate(dense_ids, start=1)
        }

        for chunk_id, rank in current_dense_rank.items():
            dense_rank[chunk_id] = min(
                dense_rank.get(chunk_id, float("inf")),
                rank,
            )

        for chunk_id, distance in zip(dense_ids, dense_distances):
            dense_distance_map[chunk_id] = min(
                dense_distance_map.get(chunk_id, float("inf")),
                distance,
            )

            rrf_scores[chunk_id] = (
                rrf_scores.get(chunk_id, 0.0)
                + 1 / (RRF_K + current_dense_rank[chunk_id])
            )

        # BM25 retrieval.
        query_tokens = tokenize(query)

        if query_tokens:
            bm25_scores = bm25.get_scores(query_tokens)

            bm25_order = sorted(
                range(len(bm25_scores)),
                key=lambda index: bm25_scores[index],
                reverse=True,
            )

            bm25_order = [
                index
                for index in bm25_order
                if bm25_scores[index] > 0
            ][:candidate_k]

            current_bm25_ids = [
                ids[index] for index in bm25_order
            ]

            current_bm25_rank = {
                chunk_id: rank
                for rank, chunk_id in enumerate(
                    current_bm25_ids,
                    start=1,
                )
            }

            for chunk_id, rank in current_bm25_rank.items():
                bm25_rank[chunk_id] = min(
                    bm25_rank.get(chunk_id, float("inf")),
                    rank,
                )

                rrf_scores[chunk_id] = (
                    rrf_scores.get(chunk_id, 0.0)
                    + 1 / (RRF_K + rank)
                )

    # 5. Rank candidates using accumulated RRF scores.
    rrf_ranked_ids = sorted(
        rrf_scores,
        key=lambda chunk_id: rrf_scores[chunk_id],
        reverse=True,
    )

    # 6. Remove duplicate chunk text.
    unique_ranked_ids = []
    seen_chunks = set()

    for chunk_id in rrf_ranked_ids:

        normalized_text = normalize_chunk(
            document_map[chunk_id]
        )

        if not normalized_text or normalized_text in seen_chunks:
            continue

        seen_chunks.add(normalized_text)
        unique_ranked_ids.append(chunk_id)

    logger.info(
        "Deduplication: %s candidates reduced to %s unique chunks.",
        len(rrf_ranked_ids),
        len(unique_ranked_ids),
    )

    # 7. Select unique candidates for reranking.
    rerank_candidate_k = min(
        max(
            top_k * RERANK_CANDIDATE_MULTIPLIER,
            MIN_RERANK_CANDIDATES,
        ),
        len(unique_ranked_ids),
    )

    rerank_candidate_ids = unique_ranked_ids[:rerank_candidate_k]

    candidate_documents = [
        document_map[chunk_id] or ""
        for chunk_id in rerank_candidate_ids
    ]

    # 8. Rerank candidates against every generated query.
    combined_reranker_scores = [
        float("-inf") for _ in candidate_documents
    ]

    for query_number, query in enumerate(queries, start=1):

        logger.info(
            "Reranking query %s/%s: %s",
            query_number,
            len(queries),
            query,
        )

        query_ranked_results = rerank_documents(
            query,
            candidate_documents,
        )

        for index, score in query_ranked_results:
            combined_reranker_scores[index] = max(
                combined_reranker_scores[index],
                float(score),
            )

    # 9. Rank by the highest score across all queries.
    reranked_indices = sorted(
        enumerate(combined_reranker_scores),
        key=lambda item: item[1],
        reverse=True,
    )

    # Keep only candidates that meet the minimum relevance threshold.
    relevant_results = [
    (index, score)
    for index, score in reranked_indices
    if score >= MIN_RERANKER_SCORE
    ]

    final_ranked = relevant_results[:top_k]

    logger.info(
    "Relevance filtering: threshold=%.2f, before=%s, after=%s",
    MIN_RERANKER_SCORE,
    len(reranked_indices),
    len(final_ranked),
    )

    # 10. Prepare final results.
    final_ids = [
        rerank_candidate_ids[index]
        for index, score in final_ranked
    ]

    reranker_scores = [
        float(score)
        for index, score in final_ranked
    ]

    final_documents = [
        document_map[chunk_id]
        for chunk_id in final_ids
    ]

    final_metadatas = [
        metadata_map[chunk_id]
        for chunk_id in final_ids
    ]

    final_dense_distances = [
        dense_distance_map.get(chunk_id)
        for chunk_id in final_ids
    ]

    final_rrf_scores = [
        rrf_scores[chunk_id]
        for chunk_id in final_ids
    ]

    # 11. Log final ranking.
    for rank, chunk_id in enumerate(final_ids, start=1):

        metadata = metadata_map[chunk_id]

        print(f"\n{'=' * 60}")
        print(f"RERANKED RESULT {rank}")
        print("Chunk index:", metadata.get("chunk_index"))
        print("Best dense rank:", dense_rank.get(chunk_id))
        print("Best BM25 rank:", bm25_rank.get(chunk_id))
        print("Best dense distance:", dense_distance_map.get(chunk_id))
        print("Combined RRF score:", rrf_scores[chunk_id])
        print("Best reranker score:", reranker_scores[rank - 1])
        print("Text:", document_map[chunk_id])

    logger.info(
        "Multi-query retrieval: queries=%s, candidates=%s, unique_candidates=%s, reranked=%s",
        len(queries),
        len(rrf_ranked_ids),
        len(unique_ranked_ids),
        len(final_ids),
    )

    return {
        "ids": [final_ids],
        "documents": [final_documents],
        "metadatas": [final_metadatas],
        "distances": [final_dense_distances],
        "rrf_scores": [final_rrf_scores],
        "reranker_scores": [reranker_scores],
    }

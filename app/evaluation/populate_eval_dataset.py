import json
import logging
from pathlib import Path

from dotenv import load_dotenv

# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

INPUT_PATH = (
    PROJECT_ROOT / "app" / "evaluation" / "eval_dataset.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "app" / "evaluation" / "eval_dataset_populated.json"
)

TOP_K = 5

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# 2. Import existing RAG pipeline
# --------------------------------------------------

from app.services.retrieval import retrieve_documents

from app.services.generation import (
    generate_answer,
    generate_retrieval_queries,
)


# --------------------------------------------------
# 3. Load original evaluation dataset
# --------------------------------------------------

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {INPUT_PATH}"
    )

with open(INPUT_PATH, "r", encoding="utf-8") as file:
    records = json.load(file)

if not isinstance(records, list) or not records:
    raise ValueError("Evaluation dataset is empty or invalid.")

logger.info("Loaded %s evaluation questions.", len(records))


# --------------------------------------------------
# 4. Process each question independently
# --------------------------------------------------

populated_records = []

for index, record in enumerate(records):

    question = record["question"]

    logger.info(
        "\nProcessing question %s/%s: %s",
        index + 1,
        len(records),
        question,
    )

    try:

        # No conversation history.
        chat_history = []

        # Generate retrieval queries.
        # With empty history, this returns [question].
        retrieval_queries = generate_retrieval_queries(
            question=question,
            chat_history=chat_history,
        )

        # Retrieve and rerank documents.
        results = retrieve_documents(
            retrieval_queries,
            top_k=TOP_K,
        )

        retrieved_documents = results["documents"][0]

        if not retrieved_documents:
            raise ValueError(
                "No relevant documents were retrieved."
            )

        # Format context exactly like the FastAPI endpoint.
        context = "\n\n".join(
            f"Context {i + 1}:\n{document}"
            for i, document in enumerate(retrieved_documents)
        )

        # Generate answer without conversation history.
        answer = generate_answer(
            question=question,
            context=context,
            chat_history=chat_history,
        )

        if not answer or not answer.strip():
            raise ValueError("Generation returned an empty answer.")

        # Preserve original ground truth and metadata.
        populated_record = {
            **record,
            "answer": answer.strip(),
            "contexts": retrieved_documents,
            "retrieval_queries": retrieval_queries,
            "retrieved_chunk_ids": results["ids"][0],
            "retrieved_metadatas": results["metadatas"][0],
            "reranker_scores": results["reranker_scores"][0],
        }

        populated_records.append(populated_record)

        logger.info("Question %s completed successfully.", index + 1)

    except Exception as error:

        logger.exception(
            "Failed to process question %s: %s",
            index + 1,
            error,
        )

        # Preserve the question for inspection.
        populated_records.append({
            **record,
            "answer": "",
            "contexts": [],
            "evaluation_error": str(error),
        })

    # Save progress after every question.
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(
            populated_records,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logger.info(
        "Progress saved: %s/%s",
        index + 1,
        len(records),
    )


# --------------------------------------------------
# 5. Final summary
# --------------------------------------------------

successful = sum(
    1 for record in populated_records
    if record.get("answer") and record.get("contexts")
)

failed = len(populated_records) - successful

print("\n" + "=" * 55)
print("          DATASET POPULATION COMPLETE")
print("=" * 55)

print(f"Total questions : {len(populated_records)}")
print(f"Successful      : {successful}")
print(f"Failed          : {failed}")
print(f"Output file     : {OUTPUT_PATH}")

if failed:
    print("\nSome questions failed. Inspect evaluation_error in the output JSON.")
else:
    print("\nAll questions successfully processed.")

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from datasets import Dataset

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from ragas import evaluate

from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.run_config import RunConfig

answer_relevancy.strictness = 1

print("Answer Relevancy strictness:", answer_relevancy.strictness)


# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise EnvironmentError("GROQ_API_KEY not found in .env")


# --------------------------------------------------
# 2. File paths
# --------------------------------------------------

DATASET_PATH = (
    PROJECT_ROOT / "app" / "evaluation" / "eval_dataset_populated.json"
)

RESULTS_PATH = (
    PROJECT_ROOT / "app" / "evaluation" / "ragas_results.csv"
)


# --------------------------------------------------
# 3. Initialize evaluator LLM
# --------------------------------------------------

print("Initializing evaluator LLM...")

evaluator_llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    n=1,
    max_retries=3,
    request_timeout=180,
    api_key=GROQ_API_KEY,
)


# --------------------------------------------------
# 4. Initialize evaluator embeddings
# --------------------------------------------------

print("Initializing evaluator embeddings...")

evaluator_embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)


# --------------------------------------------------
# 5. Load dataset
# --------------------------------------------------

print("Loading evaluation dataset...")

if not DATASET_PATH.exists():
    raise FileNotFoundError(DATASET_PATH)

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    records = json.load(file)


# --------------------------------------------------
# 6. Validate dataset
# --------------------------------------------------

required_fields = {
    "question",
    "answer",
    "contexts",
    "ground_truth",
}

if not isinstance(records, list) or not records:
    raise ValueError("Evaluation dataset is empty or invalid.")

for index, record in enumerate(records):

    missing_fields = required_fields - record.keys()

    if missing_fields:
        raise ValueError(
            f"Record {index + 1} missing: {missing_fields}"
        )

    if not isinstance(record["question"], str) or not record["question"].strip():
        raise ValueError(f"Record {index + 1}: empty question")

    if not isinstance(record["answer"], str) or not record["answer"].strip():
        raise ValueError(f"Record {index + 1}: empty answer")

    if (
        not isinstance(record["contexts"], list)
        or not record["contexts"]
        or not all(
            isinstance(context, str) and context.strip()
            for context in record["contexts"]
        )
    ):
        raise ValueError(f"Record {index + 1}: invalid contexts")

    if (
        not isinstance(record["ground_truth"], str)
        or not record["ground_truth"].strip()
    ):
        raise ValueError(f"Record {index + 1}: empty ground_truth")


print(f"Loaded {len(records)} evaluation questions.")

evaluation_records = [
    {
        "question": record["question"],
        "answer": record["answer"],
        "contexts": record["contexts"],
        "ground_truth": record["ground_truth"],
    }
    for record in records
]

dataset = Dataset.from_list(evaluation_records)


# --------------------------------------------------
# 7. Configure RAGAS execution
# --------------------------------------------------

run_config = RunConfig(
    timeout=180,
    max_retries=3,
    max_wait=30,
    max_workers=1,
    log_tenacity=True,
)


# --------------------------------------------------
# 8. Run evaluation
# --------------------------------------------------

print("\nStarting RAGAS evaluation...")
print("Concurrency: 1")
print("Timeout: 180 seconds")
print("Metrics: 4")

results = evaluate(
    dataset=dataset,
    metrics=[
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ],
    llm=evaluator_llm,
    embeddings=evaluator_embeddings,
    run_config=run_config,
    raise_exceptions=False,
)


# --------------------------------------------------
# 9. Save individual results
# --------------------------------------------------

df = results.to_pandas()

RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(RESULTS_PATH, index=False)

print("\nResults saved to:")
print(RESULTS_PATH)


# --------------------------------------------------
# 10. Check evaluation completeness
# --------------------------------------------------

metric_names = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
]

print("\n========================================")
print("          EVALUATION RESULTS")
print("========================================")

for metric in metric_names:

    if metric not in df.columns:
        continue

    valid = df[metric].count()
    total = len(df)
    score = df[metric].mean()

    print(f"\n{metric}")
    print(f"Average score: {score:.4f}")
    print(f"Successful evaluations: {valid}/{total}")
    print(f"Missing scores: {df[metric].isna().sum()}")


print("\nEvaluation finished.")




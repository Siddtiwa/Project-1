from sentence_transformers import CrossEncoder

RERANKER_MODEL_NAME = "Qwen/Qwen3-Reranker-0.6B"

reranker = CrossEncoder(
    "Qwen/Qwen3-Reranker-0.6B",
    prompts={
        "document_qa": (
            "Given a question and a document passage, determine "
            "how directly the passage answers the question. "
            "Prioritize passages containing the actual answer "
            "over passages that are merely related to the topic."
        )
    },
    default_prompt_name="document_qa",
)

def rerank_documents(question: str, documents: list[str]):
    pairs = [
        (question, document)
        for document in documents
    ]

    scores = reranker.predict(pairs)

    return sorted(
        enumerate(scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )
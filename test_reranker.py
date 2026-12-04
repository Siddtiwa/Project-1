from app.core.reranker import rerank_documents

question = "Can an organization introduce additional controls?"

documents = [
    "NOTE 1 Organizations can design controls as required, or identify them from any source.",
    "NOTE 3 The information security controls listed in Annex A are not exhaustive and additional information security controls can be included if needed.",
    "Annex A contains a list of possible information security controls.",
]

results = rerank_documents(question, documents)

for rank, (index, score) in enumerate(results, start=1):
    print(f"\nRank: {rank}")
    print(f"Score: {float(score):.4f}")
    print(documents[index])
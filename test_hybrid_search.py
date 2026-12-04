
from vector_store.hybrid_search import hybrid_search

question = "What is supervised learning?"

results = hybrid_search(
    question,
    top_k=3,
    alpha=0.5
)

print("\nHYBRID SEARCH RESULTS\n")

for result in results:

    print("Document:", result["source"])
    print("Page:", result["page"])
    print("Hybrid Score:", result["score"])
    print("BM25 Score:", result["bm25_score"])
    print("Semantic Score:", result["semantic_score"])
    print("Content:", result["chunk"])

    print("-" * 50)

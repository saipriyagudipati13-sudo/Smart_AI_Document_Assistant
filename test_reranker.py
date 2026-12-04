
from embeddings.reranker import DocumentReranker


# Initialize reranker
reranker = DocumentReranker()


# Sample question
question = "What are the benefits of machine learning?"


# Sample document chunks
chunks = [
    {
        "text": "Machine learning is a branch of artificial intelligence.",
        "source": "document1.pdf",
        "page": 1
    },
    {
        "text": "Machine learning helps automate tasks, identify patterns, and make predictions using data.",
        "source": "document1.pdf",
        "page": 5
    },
    {
        "text": "Computer science includes algorithms, programming, and data structures.",
        "source": "document2.pdf",
        "page": 2
    },
    {
        "text": "Machine learning can improve decision making and support predictive analytics.",
        "source": "document3.pdf",
        "page": 8
    }
]


# Perform reranking
results = reranker.rerank(
    question,
    chunks,
    top_k=3
)


# Display results
print("\n===== RERANKING RESULTS =====\n")

for index, chunk in enumerate(results, start=1):

    print(f"Rank: {index}")
    print(f"Score: {chunk['rerank_score']}")
    print(f"Text: {chunk['text']}")
    print(f"Source: {chunk['source']}")
    print(f"Page: {chunk['page']}")

    print("-" * 50)

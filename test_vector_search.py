
from embeddings.embedding_generator import generate_embeddings

from vector_store.store import (
    search_vector_store,
    get_all_chunks
)

# Check stored documents
chunks = get_all_chunks()

print("Total stored chunks:", len(chunks))

# Search question
question = "What is supervised learning?"

# Generate question embedding
question_embedding = generate_embeddings(
    [question]
)[0]

# Search vector store
results = search_vector_store(
    question_embedding,
    top_k=2
)

print("\nSearch Results:\n")

for result in results:

    print("Document:", result["source"])

    print("Page:", result["page"])

    print("Score:", result["score"])

    print("Content:", result["chunk"])

    print("-" * 40)

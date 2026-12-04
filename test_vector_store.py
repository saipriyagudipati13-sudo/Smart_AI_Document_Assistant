
from vector_store.store import save_vector_store

from embeddings.embedding_generator import generate_embeddings

chunks = [
    "Machine Learning is a branch of Artificial Intelligence.",
    "Supervised Learning uses labelled data."
]

# Generate REAL MiniLM embeddings
embeddings = generate_embeddings(chunks)

metadata = [
    {
        "source": "sample.pdf",
        "page": 1
    },
    {
        "source": "sample.pdf",
        "page": 2
    }
]

# Save actual 384-dimensional embeddings
save_vector_store(
    chunks,
    embeddings,
    metadata
)

print("Vector store saved successfully!")
print("Embedding dimensions:", embeddings.shape)

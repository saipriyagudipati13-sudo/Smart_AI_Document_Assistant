
import os
import pickle
import numpy as np


# -------------------------------
# VECTOR STORE CONFIGURATION
# -------------------------------

STORE_PATH = os.path.join(
    os.path.dirname(__file__),
    "vector_store.pkl"
)


# -------------------------------
# CHECK VECTOR STORE
# -------------------------------

def vector_store_exists():
    """Check whether the vector store file exists."""

    return os.path.exists(STORE_PATH)


# -------------------------------
# SAVE VECTOR STORE
# -------------------------------

def save_vector_store(chunks, embeddings, metadata):
    """
    Save document chunks, embeddings and metadata.
    """

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    if len(chunks) != len(metadata):
        raise ValueError(
            "Number of chunks and metadata entries must match."
        )

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks and embeddings must match."
        )

    data = {
        "chunks": list(chunks),
        "embeddings": embeddings,
        "metadata": list(metadata)
    }

    os.makedirs(
        os.path.dirname(STORE_PATH),
        exist_ok=True
    )

    temp_path = STORE_PATH + ".tmp"

    try:
        with open(temp_path, "wb") as file:
            pickle.dump(data, file)

        os.replace(temp_path, STORE_PATH)

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


# -------------------------------
# LOAD VECTOR STORE
# -------------------------------

def load_vector_store():
    """Load saved chunks, embeddings and metadata."""

    if not vector_store_exists():
        return None

    with open(STORE_PATH, "rb") as file:
        data = pickle.load(file)

    required_keys = [
        "chunks",
        "embeddings",
        "metadata"
    ]

    for key in required_keys:
        if key not in data:
            raise ValueError(
                f"Invalid vector store: missing {key}"
            )

    if not (
        len(data["chunks"])
        == len(data["embeddings"])
        == len(data["metadata"])
    ):
        raise ValueError(
            "Vector store data is inconsistent."
        )

    return data


# -------------------------------
# GET ALL DOCUMENT CHUNKS
# -------------------------------

def get_all_chunks():
    """
    Return all chunks with their document metadata.
    """

    data = load_vector_store()

    if not data:
        return []

    results = []

    for chunk, metadata in zip(
        data["chunks"],
        data["metadata"]
    ):

        item = metadata.copy()

        item["chunk"] = chunk

        results.append(item)

    return results


# -------------------------------
# SEARCH VECTOR STORE
# -------------------------------

def search_vector_store(query_embedding, top_k=5):
    """
    Retrieve the most similar document chunks
    using cosine similarity.
    """

    data = load_vector_store()

    if not data or not data["chunks"]:
        return []

    embeddings = np.asarray(
        data["embeddings"],
        dtype=np.float32
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    if embeddings.ndim != 2:
        raise ValueError("Stored embeddings must be 2D.")

    if embeddings.shape[1] != query_embedding.shape[0]:
        raise ValueError("Embedding dimensions do not match.")

    similarities = np.dot(
        embeddings,
        query_embedding
    ) / (
        np.linalg.norm(embeddings, axis=1)
        * np.linalg.norm(query_embedding)
        + 1e-10
    )

    ranked_indices = np.argsort(
        similarities
    )[::-1][:top_k]

    results = []

    for index in ranked_indices:

        item = data["metadata"][index].copy()

        item["chunk"] = data["chunks"][index]

        item["score"] = float(
            similarities[index]
        )

        results.append(item)

    return results


# -------------------------------
# DELETE DOCUMENT
# -------------------------------

def delete_document_from_vector_store(filename):
    """
    Delete all chunks belonging to a document.
    Preserve all other documents.
    """

    data = load_vector_store()

    if not data:
        return 0

    keep_indices = [
        index
        for index, item in enumerate(data["metadata"])
        if item.get("source") != filename
    ]

    deleted_count = (
        len(data["chunks"]) - len(keep_indices)
    )

    if deleted_count == 0:
        return 0

    remaining_chunks = [
        data["chunks"][index]
        for index in keep_indices
    ]

    remaining_metadata = [
        data["metadata"][index]
        for index in keep_indices
    ]

    remaining_embeddings = np.asarray(
        data["embeddings"]
    )[keep_indices]

    save_vector_store(
        remaining_chunks,
        remaining_embeddings,
        remaining_metadata
    )

    return deleted_count

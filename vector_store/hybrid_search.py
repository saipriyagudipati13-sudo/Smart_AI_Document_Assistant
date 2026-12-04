
import numpy as np
import re

from rank_bm25 import BM25Okapi

from embeddings.embedding_generator import generate_embeddings

from vector_store.store import (
    get_all_chunks,
    load_vector_store
)


def tokenize(text):
    """Convert text into lowercase tokens."""

    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


def hybrid_search(question, top_k=3, alpha=0.5):
    """
    Combine BM25 keyword search and MiniLM semantic search.

    alpha:
        0.0 = BM25 only
        0.5 = Equal importance
        1.0 = Semantic search only
    """

    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")

    if top_k <= 0:
        return []

    # -----------------------------
    # 1. GET STORED CHUNKS
    # -----------------------------

    chunks = get_all_chunks()

    if not chunks:
        return []

    data = load_vector_store()

    if not data:
        return []

    embeddings = np.asarray(
        data["embeddings"],
        dtype=np.float32
    )

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks and embeddings do not match."
        )

    documents = [
        item["chunk"] for item in chunks
    ]

    # -----------------------------
    # 2. BM25 KEYWORD SEARCH
    # -----------------------------

    tokenized_docs = [
        tokenize(doc) for doc in documents
    ]

    query_tokens = tokenize(question)

    bm25_scores = np.zeros(
        len(chunks),
        dtype=float
    )

    if query_tokens and any(tokenized_docs):

        bm25 = BM25Okapi(tokenized_docs)

        raw_scores = np.asarray(
            bm25.get_scores(query_tokens),
            dtype=float
        )

        # Remove negative IDF-related scores
        bm25_scores = np.clip(
            raw_scores,
            0,
            None
        )

        # Normalize scores
        maximum = bm25_scores.max()

        if maximum > 0:
            bm25_scores = (
                bm25_scores / maximum
            )

    # -----------------------------
    # 3. SEMANTIC SEARCH
    # -----------------------------

    question_embedding = np.asarray(
        generate_embeddings([question])[0],
        dtype=np.float32
    )

    if embeddings.shape[1] != len(question_embedding):
        raise ValueError(
            "Embedding dimensions do not match."
        )

    similarities = np.dot(
        embeddings,
        question_embedding
    ) / (
        np.linalg.norm(embeddings, axis=1)
        * np.linalg.norm(question_embedding)
        + 1e-10
    )

    # Keep only non-negative cosine similarities
    semantic_scores = np.clip(
        similarities,
        0,
        None
    )

    maximum = semantic_scores.max()

    if maximum > 0:
        semantic_scores = (
            semantic_scores / maximum
        )

    # -----------------------------
    # 4. COMBINE SCORES
    # -----------------------------

    hybrid_scores = (
        alpha * semantic_scores
        + (1 - alpha) * bm25_scores
    )

    # -----------------------------
    # 5. RANK RESULTS
    # -----------------------------

    ranked_indices = np.argsort(
        hybrid_scores
    )[::-1][:min(top_k, len(chunks))]

    results = []

    for index in ranked_indices:

        result = chunks[index].copy()

        result["score"] = float(
            hybrid_scores[index]
        )

        result["bm25_score"] = float(
            bm25_scores[index]
        )

        result["semantic_score"] = float(
            semantic_scores[index]
        )

        results.append(result)

    return results

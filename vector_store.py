
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer
from embeddings.reranker import DocumentReranker


# ==========================================
# LOAD MULTILINGUAL EMBEDDING MODEL
# ==========================================

embedding_model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)


# ==========================================
# VECTOR STORE CLASS
# ==========================================

class VectorStore:

    def __init__(self):

        self.index = None
        self.chunks = []

        # Initialize reranker lazily
        self.reranker = None


    # ======================================
    # ADD DOCUMENTS TO FAISS
    # ======================================

    def add_documents(self, chunks):

        self.chunks = chunks

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        embeddings = embedding_model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        embeddings = np.asarray(
            embeddings,
            dtype="float32"
        )

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(
            dimension
        )

        self.index.add(embeddings)

        print(
            f"Successfully added {len(chunks)} chunks to FAISS."
        )


    # ======================================
    # SEARCH AND RERANK DOCUMENTS
    # ======================================

    def search(
        self,
        query,
        top_k=3,
        selected_docs=None
    ):

        # Check whether FAISS index exists
        if self.index is None:
            return []

        if not self.chunks:
            return []

        # ==================================
        # STEP 1: GENERATE QUERY EMBEDDING
        # ==================================

        query_vector = embedding_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        query_vector = np.asarray(
            query_vector,
            dtype="float32"
        )


        # ==================================
        # STEP 2: RETRIEVE CANDIDATE CHUNKS
        # ==================================

        candidate_k = min(
            max(10, top_k),
            len(self.chunks)
        )

        scores, indices = self.index.search(
            query_vector,
            candidate_k
        )


        # ==================================
        # STEP 3: COLLECT CANDIDATE CHUNKS
        # ==================================

        candidates = []

        for score, idx in zip(
            scores[0],
            indices[0]
        ):

            if idx < 0:
                continue

            chunk = self.chunks[idx]

            # Filter selected documents
            if (
                selected_docs
                and chunk["source"] not in selected_docs
            ):
                continue

            result = chunk.copy()

            # Preserve FAISS similarity score
            result["score"] = float(score)

            candidates.append(result)


        if not candidates:
            return []


        # ==================================
        # STEP 4: INITIALIZE RERANKER
        # ==================================

        if self.reranker is None:

            print("Initializing Cross-Encoder...")

            self.reranker = DocumentReranker()

            print("Cross-Encoder ready!")


        # ==================================
        # STEP 5: APPLY CROSS-ENCODER
        # ==================================

        print(
            f"Reranking {len(candidates)} candidate chunks..."
        )

        reranked_results = self.reranker.rerank(
            question=query,
            chunks=candidates,
            top_k=top_k
        )


        # ==================================
        # STEP 6: RETURN BEST CHUNKS
        # ==================================

        print(
            f"Returning {len(reranked_results)} reranked chunks."
        )

        return reranked_results

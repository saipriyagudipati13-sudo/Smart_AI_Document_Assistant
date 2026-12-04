
from sentence_transformers import CrossEncoder


class DocumentReranker:

    def __init__(self):

        print("Loading Cross-Encoder model...")

        self.model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

        print("Cross-Encoder model loaded successfully!")

    def rerank(self, question, chunks, top_k=3):

        if not chunks:
            return []

        pairs = [
            [question, chunk["text"]]
            for chunk in chunks
        ]

        scores = self.model.predict(pairs)

        ranked_chunks = []

        for chunk, score in zip(chunks, scores):

            result = chunk.copy()

            result["rerank_score"] = float(score)

            ranked_chunks.append(result)

        ranked_chunks.sort(
            key=lambda x: x["rerank_score"],
            reverse=True
        )

        return ranked_chunks[:top_k]

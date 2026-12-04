
from llm import generate_response

from vector_store.hybrid_search import hybrid_search


def answer_question(
    question,
    language="English",
    selected_docs=None
):

    # Retrieve relevant chunks using hybrid search
    results = hybrid_search(
        question,
        top_k=8,
        alpha=0.5
    )

    # Filter selected documents if provided
    if selected_docs:
        results = [
            item for item in results
            if item["source"] in selected_docs
        ]

    if not results:
        return {
            "answer": "No relevant information found.",
            "sources": []
        }

    # Build document context
    context = ""

    for i, item in enumerate(results):

        context += f"""
SOURCE {i + 1}
Document: {item['source']}
Page: {item['page']}
Content: {item['chunk']}
"""

    # Gemini prompt
    prompt = f"""
You are a helpful document assistant.

Answer the user's question using ONLY
the provided document context.

Rules:
1. Do not invent information.
2. If the answer is unavailable, say so.
3. Give a clear and simple explanation.
4. Answer in {language}.
5. Mention relevant page numbers.
6. Do not invent sources or page numbers.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}
"""

    answer = generate_response(prompt)

    sources = [
        {
            "source": item["source"],
            "page": item["page"],
            "score": item["score"]
        }
        for item in results
    ]

    return {
        "answer": answer,
        "sources": sources
    }


from llm import generate_response


def answer_question(
    question,
    vector_store,
    language="English",
    selected_docs=None
):

    results = vector_store.search(
        query=question,
        top_k=8,
        selected_docs=selected_docs
    )

    if not results:
        return {
            "answer": "No relevant information found.",
            "sources": []
        }

    context = ""

    for i, item in enumerate(results):

        context += f"""
        SOURCE {i+1}
        Document: {item['source']}
        Page: {item['page']}
        Content: {item['text']}
        """

    prompt = f"""
    You are a helpful document assistant.

    Answer the user's question using ONLY
    the provided document context.

    Rules:
    1. Do not invent information.
    2. If the answer is unavailable, say so.
    3. Give a clear and simple explanation.
    4. Answer in {language}.
    5. Do not invent page numbers or sources.

    DOCUMENT CONTEXT:
    {context}

    USER QUESTION:
    {question}
    """

    answer = generate_response(prompt)

    sources = [
        {
            "document": item["source"],
            "page": item["page"],
            "score": item["score"]
        }
        for item in results
    ]

    return {
        "answer": answer,
        "sources": sources
    }

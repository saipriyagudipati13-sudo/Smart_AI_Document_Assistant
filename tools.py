
import json
import re

from llm import generate_response


def compare_documents(
    vector_store,
    document_a,
    document_b
):

    query_a = vector_store.search(
        "Main concepts, methods and applications",
        top_k=6,
        selected_docs=[document_a]
    )

    query_b = vector_store.search(
        "Main concepts, methods and applications",
        top_k=6,
        selected_docs=[document_b]
    )

    if not query_a or not query_b:
        return "Insufficient content for comparison."

    context_a = "\n".join(
        x["text"] for x in query_a
    )

    context_b = "\n".join(
        x["text"] for x in query_b
    )

    prompt = f"""
    Compare these two documents.

    DOCUMENT A: {document_a}
    {context_a}

    DOCUMENT B: {document_b}
    {context_b}

    Explain:
    1. Main concepts
    2. Similarities
    3. Differences
    4. Applications
    5. Conclusion

    Use a comparison table where useful.
    Do not invent facts.
    """

    return generate_response(prompt)


def generate_quiz(
    vector_store,
    selected_docs,
    number=5
):

    results = vector_store.search(
        "Important definitions, concepts and facts",
        top_k=15,
        selected_docs=selected_docs
    )

    if not results:
        return []

    context = "\n".join(
        item["text"] for item in results
    )

    prompt = f"""
    Create exactly {number} MCQs using the
    following document content.

    Return valid JSON only.

    Format:
    {{
      "questions": [
        {{
          "question": "Question text",
          "options": {{
            "A": "Option A",
            "B": "Option B",
            "C": "Option C",
            "D": "Option D"
          }},
          "answer": "A",
          "explanation": "Explanation"
        }}
      ]
    }}

    DOCUMENT:
    {context}
    """

    response = generate_response(prompt)

    try:
        match = re.search(
            r"\{.*\}",
            response,
            re.DOTALL
        )

        if not match:
            return []

        data = json.loads(match.group())

        questions = data.get("questions", [])

        valid_questions = []

        for q in questions:

            if (
                isinstance(q, dict)
                and isinstance(q.get("options"), dict)
                and q.get("answer") in q["options"]
                and q.get("question")
            ):
                valid_questions.append(q)

        return valid_questions[:number]

    except (ValueError, TypeError):
        return []


def translate_answer(answer, language):

    prompt = f"""
    Translate the following answer into {language}.

    Preserve its original meaning.
    Keep technical terms understandable.
    Do not add new information.

    TEXT:
    {answer}
    """

    return generate_response(prompt)

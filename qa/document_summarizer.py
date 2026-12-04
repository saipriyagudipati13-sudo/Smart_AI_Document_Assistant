
from llm import generate_response

def summarize_document(document_text, summary_type="Detailed Summary"):

    if not document_text or not document_text.strip():
        return "No document text available for summarization."

    prompt = f"""
    You are an intelligent document summarization assistant.

    Summarize the following document.

    Summary type: {summary_type}

    Instructions:
    1. Understand the complete document.
    2. Identify important information.
    3. Preserve important facts and figures.
    4. Use clear and simple language.
    5. Organize the summary with headings and bullet points.
    6. Do not invent information that is not in the document.

    Document:
    {document_text}

    Generate the summary:
    """

    try:
        summary = generate_response(prompt)
        return summary

    except Exception as e:
        return f"Error generating summary: {str(e)}"

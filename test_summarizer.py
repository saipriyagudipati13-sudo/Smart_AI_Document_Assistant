
from qa.document_summarizer import summarize_document

sample_text = """
Artificial Intelligence is transforming modern industries.
Machine learning enables computers to learn from data.
Deep learning is a subset of machine learning.
AI is used in healthcare, education, finance and transportation.
"""

result = summarize_document(
    sample_text,
    "Short Summary"
)

print(result)

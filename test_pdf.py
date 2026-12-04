
from document_processing.pdf_extractor import extract_text_from_pdf

pdf_path = "sample.pdf"

text = extract_text_from_pdf(pdf_path)

if text:
    print("PDF Text Extracted Successfully!")
    print(text)
else:
    print("No text extracted.")

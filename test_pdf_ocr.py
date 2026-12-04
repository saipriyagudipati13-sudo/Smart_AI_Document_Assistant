
from document_processing.pdf_extractor import extract_pages_from_pdf

pdf_path = r"C:\Users\home\OneDrive\Desktop\Smart_AI_Document_Assistant\scanned_page.pdf"
pages = extract_pages_from_pdf(pdf_path)

for page in pages:

    print("\nPage:", page["page_number"])

    print("Extracted text:")

    print(page["text"][:500])

from document_processing.pdf_extractor import extract_text_from_pdf
from document_processing.text_chunker import split_text_into_chunks

# Extract text from PDF
text = extract_text_from_pdf("sample.pdf")

# Divide text into chunks
chunks = split_text_into_chunks(
    text,
    chunk_size=100,
    overlap=20
)

print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i + 1}:")
    print(chunk)
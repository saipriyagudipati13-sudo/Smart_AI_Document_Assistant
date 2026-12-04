
from document_processing.pdf_extractor import extract_text_from_pdf
from document_processing.text_chunker import split_text_into_chunks
from embeddings.embedding_generator import generate_embeddings


# Extract text from PDF
text = extract_text_from_pdf("sample.pdf")

# Split text into chunks
chunks = split_text_into_chunks(
    text,
    chunk_size=100,
    overlap=20
)

# Generate embeddings
embeddings = generate_embeddings(chunks)

print("Total chunks:", len(chunks))
print("Embeddings generated successfully!")

print("Embedding shape:", embeddings.shape)

print("\nFirst embedding:")
print(embeddings[0])


from document_processing.pdf_extractor import extract_text_from_pdf

from document_processing.text_chunker import split_text_into_chunks

from embeddings.embedding_generator import generate_embeddings

from vector_store.store import save_vector_store

from qa.question_answering import answer_question


# Step 1: Extract PDF text
text = extract_text_from_pdf("sample.pdf")


# Step 2: Split text into chunks
chunks = split_text_into_chunks(
    text,
    chunk_size=100,
    overlap=20
)


# Step 3: Generate embeddings
embeddings = generate_embeddings(chunks)


# Step 4: Save vector store
save_vector_store(chunks, embeddings)


# Step 5: Ask a question
question = input("\nEnter your question: ")


# Step 6: Generate answer
answer = answer_question(question)


# Step 7: Display answer
print("\nAI Answer:")
print(answer)

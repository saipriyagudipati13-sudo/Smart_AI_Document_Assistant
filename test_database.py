
from database.db_manager import (
    create_tables,
    save_document,
    save_chat,
    get_documents,
    get_chat_history
)

# Create tables
create_tables()

# Test document storage
save_document("sample.pdf")

# Test chat storage
save_chat(
    "What is Artificial Intelligence?",
    "Artificial Intelligence enables machines to perform tasks that normally require human intelligence."
)

# Retrieve documents
print("\nUploaded Documents:")
print(get_documents())

# Retrieve chat history
print("\nChat History:")
print(get_chat_history())

print("\nDatabase test completed successfully!")

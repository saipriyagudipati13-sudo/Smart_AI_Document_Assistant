# Smart AI Document Assistant

An AI-powered document assistant that helps users interact with PDF documents using Large Language Models (LLMs) and Retrieval-Augmented Generation (RAG).

## Features
- Upload and process PDF documents.
- Ask questions about uploaded documents.
- Retrieve relevant information using semantic search.
- Generate answers using Gemini AI.
- Display document sources and page references.
- Extract text from scanned PDFs using OCR.

## Technologies Used
- Python
- Streamlit
- Gemini API
- FAISS
- Sentence Transformers
- PyMuPDF
- Python-dotenv

## Installation

1. Clone the repository:
   `git clone YOUR_GITHUB_REPOSITORY_URL`

2. Navigate into the project:
   `cd Smart_AI_Document_Assistant`

3. Create a virtual environment:
   `python -m venv venv`

4. Activate it:
   `venv\Scripts\activate`

5. Install dependencies:
   `pip install -r requirements.txt`

6. Create a `.env` file and add your Gemini API key:
   `GEMINI_API_KEY=your_api_key`

7. Run the application:
   `streamlit run app.py`

## Author
Saipriya Gudipati
import os
import uuid

import numpy as np
import streamlit as st

from document_processing.pdf_extractor import extract_pages_from_pdf
from document_processing.text_chunker import split_text_into_chunks
from embeddings.embedding_generator import generate_embeddings

from vector_store.store import (
    save_vector_store,
    load_vector_store,
    vector_store_exists,
    delete_document_from_vector_store,
)

from qa.question_answering import answer_question
from qa.document_summarizer import summarize_document

from database.db_manager import (
    create_tables,
    save_document,
    save_chat,
    get_documents,
    get_chat_history,
    delete_chat_history,
    delete_document,
)


# =========================================================
# INITIALIZATION
# =========================================================
# INITIALIZATION

st.set_page_config(
    page_title="Smart AI Document Assistant",
    page_icon="📚",
    layout="wide",
)

create_tables()
os.makedirs("uploads", exist_ok=True)

# ADD THE UPDATED DEFAULTS DICTIONARY HERE

DEFAULTS = {
    "document_processed": False,
    "processed_files": [],
    "chat_history": [],
    "confirm_delete_chat": False,
    "generated_summary": None,
    "summary_document": None,
    "summary_type": None,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# Restore document status from the persistent vector store.
try:
    if vector_store_exists():
        saved_data = load_vector_store()
        if saved_data and saved_data.get("chunks"):
            st.session_state.document_processed = True
            st.session_state.processed_files = list(
                dict.fromkeys(
                    item["source"] for item in saved_data["metadata"]
                )
            )
except Exception as error:
    st.warning(f"Could not restore previous documents: {error}")


st.markdown(
    """
    <style>
    .main-title {
        font-size: 35px;
        font-weight: bold;
        text-align: center;
    }
    .subtitle {
        text-align: center;
        color: gray;
        font-size: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_available_documents():
    """Return saved PDF documents whose paths still exist."""
    available = {}
    for row in get_documents():
        if len(row) >= 3:
            filename = row[0]
            file_path = row[2]
            if file_path and os.path.isfile(file_path):
                available[filename] = file_path
    return available


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.title("📚 Document Assistant")
    st.write("Your AI-powered PDF assistant")
    st.divider()

    page = st.radio(
        "Choose a section",
        [
            "Home",
            "Upload Documents",
            "Chat Assistant",
            "Document Summarization",
            "About",
        ],
    )

    st.divider()
    st.subheader("Document Status")

    if st.session_state.document_processed:
        st.success("Documents processed")
    else:
        st.warning("No documents processed")

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.confirm_delete_chat = True

    if st.session_state.confirm_delete_chat:
        st.warning("Are you sure you want to permanently delete all saved chats?")
        yes_col, no_col = st.columns(2)

        with yes_col:
            if st.button("Yes, Delete", key="confirm_clear_chat"):
                try:
                    delete_chat_history()
                    st.session_state.chat_history = []
                    st.session_state.confirm_delete_chat = False
                    st.success("Chat history deleted.")
                    st.rerun()
                except Exception as error:
                    st.error(f"Could not delete chat history: {error}")

        with no_col:
            if st.button("Cancel", key="cancel_clear_chat"):
                st.session_state.confirm_delete_chat = False
                st.rerun()


# =========================================================
# HOME PAGE
# =========================================================

if page == "Home":
    st.markdown(
        '<p class="main-title">📚 Smart AI Document Assistant</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="subtitle">Upload documents, ask questions, '
        'and generate summaries using AI.</p>',
        unsafe_allow_html=True,
    )
    st.divider()

    col1, col2, col3 = st.columns(3)
    col1.metric("Architecture", "RAG")
    col2.metric("Language Model", "Gemini")
    col3.metric("Embedding Model", "MiniLM")

    st.subheader("How it works")
    st.write(
        """
        1. Upload PDF documents.
        2. Extract text from PDFs (including OCR if configured).
        3. Split document text into smaller chunks.
        4. Generate MiniLM embeddings.
        5. Retrieve relevant information for a question.
        6. Generate an answer using Gemini.
        7. Generate summaries of uploaded documents.
        """
    )
    st.info("Choose Upload Documents from the sidebar to get started.")


# =========================================================
# UPLOAD DOCUMENTS PAGE
# =========================================================

elif page == "Upload Documents":
    st.title("📄 Upload Your Documents")
    st.write("Upload one or more PDF files.")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Process Documents", type="primary"):
        new_chunks = []
        new_metadata = []
        processed_documents = []

        try:
            with st.spinner("Processing documents..."):
                for uploaded_file in uploaded_files:
                    unique_name = f"{uuid.uuid4().hex}_{uploaded_file.name}"
                    pdf_path = os.path.join("uploads", unique_name)

                    with open(pdf_path, "wb") as output_file:
                        output_file.write(uploaded_file.getbuffer())

                    pages = extract_pages_from_pdf(pdf_path)

                    document_chunks = []
                    document_metadata = []

                    for page_data in pages:
                        page_text = page_data.get("text", "").strip()
                        if not page_text:
                            continue

                        chunks = split_text_into_chunks(
                            page_text,
                            chunk_size=100,
                            overlap=20,
                        )

                        for chunk in chunks:
                            document_chunks.append(chunk)
                            document_metadata.append(
                                {
                                    "source": uploaded_file.name,
                                    "page": page_data["page_number"],
                                }
                            )

                    if document_chunks:
                        new_chunks.extend(document_chunks)
                        new_metadata.extend(document_metadata)
                        processed_documents.append(
                            {
                                "filename": uploaded_file.name,
                                "file_path": pdf_path,
                            }
                        )
                    else:
                        os.remove(pdf_path)

            if not new_chunks:
                st.error(
                    "No readable text was found. For scanned PDFs, "
                    "check that OCR is configured in pdf_extractor.py."
                )
            else:
                with st.spinner("Generating document embeddings..."):
                    new_embeddings = np.asarray(
                        generate_embeddings(new_chunks)
                    )

                existing_data = (
                    load_vector_store() if vector_store_exists() else None
                )

                # Preserve existing documents and replace matching filenames.
                if existing_data and existing_data.get("chunks"):
                    new_filenames = {
                        item["filename"] for item in processed_documents
                    }

                    keep_indices = [
                        index
                        for index, metadata in enumerate(existing_data["metadata"])
                        if metadata["source"] not in new_filenames
                    ]

                    old_chunks = [
                        existing_data["chunks"][index]
                        for index in keep_indices
                    ]
                    old_metadata = [
                        existing_data["metadata"][index]
                        for index in keep_indices
                    ]
                    old_embeddings = np.asarray(
                        existing_data["embeddings"]
                    )[keep_indices]

                    final_chunks = old_chunks + new_chunks
                    final_metadata = old_metadata + new_metadata

                    if len(old_embeddings) > 0:
                        final_embeddings = np.vstack(
                            [old_embeddings, new_embeddings]
                        )
                    else:
                        final_embeddings = new_embeddings
                else:
                    final_chunks = new_chunks
                    final_metadata = new_metadata
                    final_embeddings = new_embeddings

                save_vector_store(
                    final_chunks,
                    final_embeddings,
                    final_metadata,
                )

                for document in processed_documents:
                    save_document(
                        document["filename"],
                        document["file_path"],
                    )

                st.session_state.document_processed = True
                st.session_state.processed_files = list(
                    dict.fromkeys(
                        item["source"] for item in final_metadata
                    )
                )

                st.success("Documents processed successfully!")
                metric_col1, metric_col2 = st.columns(2)
                metric_col1.metric("New Text Chunks", len(new_chunks))
                metric_col2.metric("Total Stored Chunks", len(final_chunks))

        except Exception as error:
            st.error(f"Document processing failed: {error}")

    # Previously uploaded documents
    st.divider()
    st.subheader("📚 Previously Uploaded Documents")

    try:
        documents = get_documents()

        if not documents:
            st.info("No documents uploaded yet.")
        else:
            for document in documents:
                filename = document[0]
                upload_time = document[1] if len(document) > 1 else "Unknown"
                pdf_path = document[2] if len(document) > 2 else None

                col1, col2 = st.columns([4, 1])
                with col1:
                    st.write(f"📄 {filename}")
                    st.caption(f"Uploaded: {upload_time}")

                with col2:
                    if st.button("🗑️ Delete", key=f"delete_{filename}"):
                        st.session_state[f"confirm_delete_{filename}"] = True

                if st.session_state.get(f"confirm_delete_{filename}", False):
                    st.warning(f"Are you sure you want to delete {filename}?")
                    yes_col, no_col = st.columns(2)

                    with yes_col:
                        if st.button(
                            "Yes, Delete",
                            key=f"confirm_delete_button_{filename}",
                        ):
                            try:
                                deleted_chunks = delete_document_from_vector_store(
                                    filename
                                )

                                if deleted_chunks > 0:
                                    delete_document(filename)

                                    if pdf_path and os.path.isfile(pdf_path):
                                        os.remove(pdf_path)

                                    remaining = (
                                        load_vector_store()
                                        if vector_store_exists()
                                        else None
                                    )

                                    if remaining and remaining.get("chunks"):
                                        st.session_state.document_processed = True
                                        st.session_state.processed_files = list(
                                            dict.fromkeys(
                                                item["source"]
                                                for item in remaining["metadata"]
                                            )
                                        )
                                    else:
                                        st.session_state.document_processed = False
                                        st.session_state.processed_files = []
                                        st.session_state.chat_history = []

                                    st.success(f"{filename} deleted.")
                                    st.rerun()
                                else:
                                    st.warning(
                                        "No matching chunks were found in the "
                                        "vector store. The PDF and database "
                                        "record were not deleted."
                                    )
                            except Exception as error:
                                st.error(f"Could not delete document: {error}")

                    with no_col:
                        if st.button(
                            "Cancel",
                            key=f"cancel_delete_button_{filename}",
                        ):
                            st.session_state[
                                f"confirm_delete_{filename}"
                            ] = False
                            st.rerun()

    except Exception as error:
        st.error(f"Could not retrieve uploaded documents: {error}")


# =========================================================
# CHAT ASSISTANT PAGE
# =========================================================

elif page == "Chat Assistant":
    st.title("💬 Chat With Your Documents")

    if not st.session_state.document_processed:
        st.warning("Please upload and process documents first.")
    else:
        st.success("Your documents are ready!")

        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.write(message["content"])

                if message.get("sources"):
                    with st.expander("View Sources"):
                        for source in message["sources"]:
                            st.write(
                                f"📄 {source['source']} "
                                f"- Page {source['page']}"
                            )

        question = st.chat_input("Ask a question about your documents...")

        if question:
            st.session_state.chat_history.append(
                {"role": "user", "content": question}
            )

            with st.chat_message("user"):
                st.write(question)

            with st.chat_message("assistant"):
                with st.spinner("Generating answer..."):
                    try:
                        result = answer_question(question)
                        answer = result["answer"]
                        sources = result.get("sources", [])

                        st.write(answer)

                        if sources:
                            with st.expander("View Sources"):
                                for source in sources:
                                    st.write(
                                        f"📄 {source['source']} "
                                        f"- Page {source['page']}"
                                    )

                        # Save chat in SQLite.
                        save_chat(question, answer)

                        st.session_state.chat_history.append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "sources": sources,
                            }
                        )

                    except Exception as error:
                        st.error(f"Could not answer the question: {error}")

        st.divider()
        st.subheader("🕘 Previous Chat History")

        try:
            history = get_chat_history()

            if history:
                for chat in history:
                    question_text = chat[0]
                    answer_text = chat[1]
                    timestamp = chat[2] if len(chat) > 2 else ""

                    with st.expander(f"Question: {question_text}"):
                        st.write("Answer:")
                        st.write(answer_text)
                        if timestamp:
                            st.caption(f"Time: {timestamp}")
            else:
                st.info("No previous conversations found.")

        except Exception as error:
            st.error(f"Could not retrieve chat history: {error}")


# =========================================================
# DOCUMENT SUMMARIZATION PAGE
# =========================================================


# =========================================================
# DOCUMENT SUMMARIZATION PAGE
# =========================================================

elif page == "Document Summarization":

    st.title("📑 Document Summarization")

    st.write(
        "Generate AI-powered summaries of your previously uploaded PDFs."
    )

    st.divider()

    try:

        available_documents = get_available_documents()

        if not available_documents:

            st.warning(
                "No accessible uploaded PDFs were found. "
                "Please upload and process a document first."
            )

        else:

            # Select PDF document
            selected_document = st.selectbox(
                "📄 Choose a PDF document",
                list(available_documents.keys())
            )

            # Select summary type
            summary_type = st.selectbox(
                "Choose Summary Type",
                [
                    "Short Summary",
                    "Detailed Summary",
                    "Key Points",
                    "Chapter-wise Summary"
                ]
            )

            # Generate summary
            if st.button(
                "✨ Generate Summary",
                type="primary",
                use_container_width=True
            ):

                pdf_path = available_documents[selected_document]

                with st.spinner(
                    "Extracting document text..."
                ):

                    pages = extract_pages_from_pdf(pdf_path)

                    document_text = "\n\n".join(
                        page.get("text", "").strip()
                        for page in pages
                        if page.get("text", "").strip()
                    )

                if not document_text:

                    st.error(
                        "No readable text was extracted from this PDF. "
                        "Check OCR configuration for scanned documents."
                    )

                else:

                    with st.spinner(
                        "Generating summary using Gemini..."
                    ):

                        summary = summarize_document(
                            document_text,
                            summary_type
                        )

                    if (
                        not summary
                        or summary.startswith("Error generating summary")
                        or summary.startswith("No document text available")
                    ):

                        st.error(
                            f"Summary generation failed: {summary}"
                        )

                    else:

                        st.session_state.generated_summary = summary

                        st.session_state.summary_document = selected_document

                        st.session_state.summary_type = summary_type

                        st.success(
                            "Summary generated successfully!"
                        )

            # Display generated summary
            if (
                st.session_state.get("generated_summary")
                and st.session_state.get("summary_document")
                == selected_document
            ):

                st.divider()

                st.subheader("📋 Generated Summary")

                st.caption(
                    f"Document: {selected_document}"
                )

                st.caption(
                    f"Summary Type: "
                    f"{st.session_state.get('summary_type', '')}"
                )

                st.markdown(
                    st.session_state.generated_summary
                )

                # Download summary
                st.download_button(
                    label="⬇️ Download Summary",
                    data=st.session_state.generated_summary,
                    file_name="document_summary.txt",
                    mime="text/plain",
                    use_container_width=True
                )

    except Exception as error:

        st.error(
            f"Summarization failed: {error}"
        )


# =========================================================
# ABOUT PAGE
# =========================================================

elif page == "About":

    st.title("ℹ️ About the Project")

    st.write("""
    Smart AI Document Assistant is a Python-based application
    that uses Retrieval-Augmented Generation (RAG).

    It allows users to upload PDF documents, ask questions
    about their content and generate intelligent summaries.

    The application retrieves relevant information from
    uploaded documents and uses Google Gemini to generate
    answers and summaries.

    SQLite is used to store uploaded document details
    and chat history.

    NumPy and Pickle are used to manage document embeddings
    and vector storage.
    """)

    st.subheader("Technology Stack")

    st.write("""
    - Python
    - Streamlit
    - Google Gemini API
    - Sentence Transformers
    - PyMuPDF
    - NumPy
    - Pickle
    - SQLite
    """)

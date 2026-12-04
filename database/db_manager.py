
import sqlite3
import os
from datetime import datetime


# ---------------- DATABASE PATH ----------------

DB_PATH = os.path.join(
    os.path.dirname(__file__),
    "assistant.db"
)


# ---------------- DATABASE CONNECTION ----------------

def get_connection():
    return sqlite3.connect(DB_PATH)


# ---------------- CREATE TABLES ----------------

def create_tables():

    conn = get_connection()
    cursor = conn.cursor()

    # Create documents table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            upload_time TEXT,
            file_path TEXT
        )
    """)

    # Create chat history table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            timestamp TEXT
        )
    """)

    # Check whether file_path column already exists
    cursor.execute("PRAGMA table_info(documents)")
    columns = [column[1] for column in cursor.fetchall()]

    # Add file_path column to an older database
    if "file_path" not in columns:
        cursor.execute("""
            ALTER TABLE documents
            ADD COLUMN file_path TEXT
        """)

    # Remove existing duplicate filenames
    cursor.execute("""
        DELETE FROM documents
        WHERE id NOT IN (
            SELECT MIN(id)
            FROM documents
            GROUP BY filename
        )
    """)

    # Prevent future duplicate filenames
    cursor.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS
        unique_document_filename
        ON documents(filename)
    """)

    conn.commit()
    conn.close()


# ---------------- SAVE DOCUMENT ----------------

def save_document(filename, file_path):

    conn = get_connection()
    cursor = conn.cursor()

    upload_time = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    # Update existing document or insert a new one
    cursor.execute("""
        SELECT id FROM documents
        WHERE filename = ?
    """, (filename,))

    existing_document = cursor.fetchone()

    if existing_document:

        cursor.execute("""
            UPDATE documents
            SET upload_time = ?, file_path = ?
            WHERE filename = ?
        """, (upload_time, file_path, filename))

    else:

        cursor.execute("""
            INSERT INTO documents
            (filename, upload_time, file_path)
            VALUES (?, ?, ?)
        """, (filename, upload_time, file_path))

    conn.commit()
    conn.close()


# ---------------- DELETE DOCUMENT ----------------

def delete_document(filename):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        DELETE FROM documents
        WHERE filename = ?
    """, (filename,))

    deleted_count = cursor.rowcount

    conn.commit()
    conn.close()

    return deleted_count


# ---------------- SAVE CHAT ----------------

def save_chat(question, answer):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO chat_history
        (question, answer, timestamp)
        VALUES (?, ?, ?)
    """, (
        question,
        answer,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()


# ---------------- GET DOCUMENTS ----------------

def get_documents():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT filename, upload_time, file_path
        FROM documents
        ORDER BY id DESC
    """)

    documents = cursor.fetchall()

    conn.close()

    return documents


# ---------------- GET CHAT HISTORY ----------------

def get_chat_history():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT question, answer, timestamp
        FROM chat_history
        ORDER BY id DESC
    """)

    history = cursor.fetchall()

    conn.close()

    return history


# ---------------- DELETE CHAT HISTORY ----------------

def delete_chat_history():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("DELETE FROM chat_history")

    conn.commit()
    conn.close()

    return True

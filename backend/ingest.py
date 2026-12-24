import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from fastembed import TextEmbedding
from pgvector.psycopg import register_vector
from pypdf import PdfReader

BASE = Path(__file__).parent
load_dotenv(BASE / ".env")
model = TextEmbedding("BAAI/bge-small-en-v1.5")

def read_pages(path):
    if path.suffix.lower() == ".pdf":
        for number, page in enumerate(PdfReader(path).pages, 1):
            yield number, page.extract_text() or ""
    else:
        yield 1, path.read_text(encoding="utf-8", errors="ignore")

def split(text, size=300, overlap=50):
    words = text.replace("\x00", "").split()
    for start in range(0, len(words), size - overlap):
        yield " ".join(words[start:start + size])
        if start + size >= len(words):
            break

with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
    register_vector(conn)
    for path in (BASE.parent / "data").iterdir():
        if path.suffix.lower() not in (".pdf", ".md"):
            continue
        rows = [(page, chunk) for page, text in read_pages(path) for chunk in split(text)]
        if not rows:
            print(f"Skipped {path.name}: no text found")
            continue
        vectors = list(model.embed([chunk for _, chunk in rows]))
        conn.execute("DELETE FROM documents WHERE name = %s", (path.name,))
        doc_id = conn.execute(
            "INSERT INTO documents (name) VALUES (%s) RETURNING id", (path.name,)
        ).fetchone()[0]
        for (page, chunk), vector in zip(rows, vectors):
            conn.execute(
                "INSERT INTO chunks (document_id, page, content, embedding) VALUES (%s, %s, %s, %s)",
                (doc_id, page, chunk, vector),
            )
        print(f"{path.name}: {len(rows)} chunks")

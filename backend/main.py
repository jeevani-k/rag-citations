import os, tempfile
from pathlib import Path

import psycopg
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from answer import answer
from ingest import add_document

app = FastAPI(title="RAG Citations")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"],
                   allow_methods=["*"], allow_headers=["*"])

class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/documents")
def documents():
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        rows = conn.execute("SELECT id, name FROM documents ORDER BY name").fetchall()
    return [{"id": i, "name": n} for i, n in rows]

@app.post("/documents")
def upload(file: UploadFile):
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in (".pdf", ".md"):
        raise HTTPException(400, "Only PDF and Markdown files are allowed")
    content = file.file.read(5_000_001)
    if len(content) > 5_000_000:
        raise HTTPException(413, "File is larger than 5 MB")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / name
        path.write_bytes(content)
        try:
            count = add_document(path)
        except Exception:
            raise HTTPException(400, "Could not process this file")
    if count == 0:
        raise HTTPException(400, "No text found in this file")
    return {"name": name, "chunks": count}

@app.post("/ask")
def ask(body: Question):
    try:
        return answer(body.question)
    except Exception as error:
        print(error)
        raise HTTPException(502, "Could not generate an answer")

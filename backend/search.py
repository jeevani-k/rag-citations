import os, sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from pgvector.psycopg import register_vector

load_dotenv(Path(__file__).parent / ".env")
embedder = TextEmbedding("BAAI/bge-small-en-v1.5")
reranker = TextCrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2")
SELECT = "SELECT c.id, d.name, c.page, c.content FROM chunks c JOIN documents d ON d.id = c.document_id "

def search(question, mode="rerank", k=5):
    vector = next(iter(embedder.query_embed(question)))
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        register_vector(conn)
        lists = [conn.execute(SELECT + "ORDER BY c.embedding <=> %s LIMIT 20", (vector,)).fetchall()]
        if mode != "vector":
            query = "replace(plainto_tsquery('english', %s)::text, '&', '|')::tsquery"
            sql = SELECT + f"WHERE c.tsv @@ {query} ORDER BY ts_rank(c.tsv, {query}) DESC LIMIT 20"
            lists.append(conn.execute(sql, (question, question)).fetchall())
    scores, rows = {}, {}
    for results in lists:
        for rank, row in enumerate(results, 1):
            rows[row[0]] = row
            scores[row[0]] = scores.get(row[0], 0) + 1 / (60 + rank)
    best = [rows[i] for i in sorted(scores, key=scores.get, reverse=True)][:20]
    if mode == "rerank" and best:
        ranked = zip(reranker.rerank(question, [r[3] for r in best]), best)
        best = [row for _, row in sorted(ranked, key=lambda x: x[0], reverse=True)]
    return best[:k]

if __name__ == "__main__":
    for _, name, page, content in search(" ".join(sys.argv[1:])):
        print(f"\n{name} (page {page})\n{content[:200]}")

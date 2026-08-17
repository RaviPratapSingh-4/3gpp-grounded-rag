"""
Embedding + pgvector storage/retrieval for the 3GPP RAG knowledge base.

Reuses the Tollgate pattern: MiniLM (sentence-transformers, 384-dim) embeddings,
pgvector cosine similarity, metadata-rich rows so every retrieved chunk carries
its citation (spec_id, clause_number) straight through to the LLM prompt.
"""
import json
import os
from pathlib import Path

import psycopg2
from psycopg2.extras import execute_values, RealDictCursor
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 384-dim, same as Tollgate
DB_DSN = os.environ.get("DATABASE_URL", "postgresql://localhost/mavenir_rag")

# Below this cosine similarity, we don't trust the match enough to answer from it.
# This threshold IS the hallucination-control mechanism, not the LLM prompt alone —
# tune it empirically once real spec data is loaded (start conservative).
RETRIEVAL_THRESHOLD = 0.45
TOP_K = 6

# ivfflat is an approximate-nearest-neighbor index — it only searches this many
# of its "lists" (clusters) per query. Default is 1, which gives poor recall
# once the index has real data (confirmed empirically: probes=1 returned 0
# results for some valid queries). 10 gives much better recall at negligible
# latency cost for a dataset this size.
IVFFLAT_PROBES = 10

_model = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def init_db():
    """Create extension + table only. Index is built separately via build_index(),
    after data is loaded — an ivfflat index trained on an empty table produces
    degenerate clustering and silently drops valid query results at query time."""
    with psycopg2.connect(DB_DSN) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute("""
                CREATE TABLE IF NOT EXISTS spec_chunks (
                    id SERIAL PRIMARY KEY,
                    spec_id TEXT NOT NULL,
                    release TEXT NOT NULL,
                    clause_number TEXT NOT NULL,
                    section_title TEXT NOT NULL,
                    page_start INT,
                    text TEXT NOT NULL,
                    embedding vector(384)
                );
            """)
        conn.commit()


def build_index():
    """Build/rebuild the ivfflat index. Call once, after all ingestion is done —
    NOT from init_db(), since ivfflat trains its clustering on whatever rows
    exist at creation time."""
    with psycopg2.connect(DB_DSN) as conn:
        with conn.cursor() as cur:
            cur.execute("DROP INDEX IF EXISTS spec_chunks_embedding_idx;")
            cur.execute("""
                CREATE INDEX spec_chunks_embedding_idx
                ON spec_chunks USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = 100);
            """)
            cur.execute("ANALYZE spec_chunks;")
        conn.commit()
    print("Index built.")


def load_jsonl(path: Path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)


def ingest_processed_file(jsonl_path: str):
    """Embed every chunk in a processed .jsonl and upsert into pgvector."""
    model = get_model()
    rows = list(load_jsonl(Path(jsonl_path)))
    if not rows:
        print(f"No chunks in {jsonl_path}, skipping.")
        return
    texts = [r["text"] for r in rows]
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)

    with psycopg2.connect(DB_DSN) as conn:
        with conn.cursor() as cur:
            values = [
                (
                    r["spec_id"], r["release"], r["clause_number"],
                    r["section_title"], r["page_start"], r["text"],
                    emb.tolist(),
                )
                for r, emb in zip(rows, embeddings)
            ]
            execute_values(
                cur,
                """INSERT INTO spec_chunks
                   (spec_id, release, clause_number, section_title, page_start, text, embedding)
                   VALUES %s""",
                values,
                template="(%s, %s, %s, %s, %s, %s, %s::vector)",
            )
        conn.commit()
    print(f"Ingested {len(rows)} chunks from {jsonl_path}")


def retrieve(query: str, top_k: int = TOP_K, threshold: float = RETRIEVAL_THRESHOLD):
    """Returns grounded chunks above the confidence threshold, or [] if nothing
    qualifies — the caller (generation layer) MUST treat [] as 'refuse to answer'."""
    model = get_model()
    q_emb = model.encode([query], normalize_embeddings=True)[0].tolist()

    with psycopg2.connect(DB_DSN) as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            # Approximate-NN recall knob — see IVFFLAT_PROBES comment above.
            cur.execute(f"SET ivfflat.probes = {IVFFLAT_PROBES};")
            cur.execute(
                """
                SELECT spec_id, release, clause_number, section_title, page_start, text,
                       1 - (embedding <=> %s::vector) AS similarity
                FROM spec_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (q_emb, q_emb, top_k),
            )
            results = cur.fetchall()

    return [r for r in results if r["similarity"] >= threshold]
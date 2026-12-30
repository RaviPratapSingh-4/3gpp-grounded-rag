import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from generate import answer_question
from store import init_db, ingest_processed_file

app = FastAPI(title="3GPP Grounded RAG Chatbot", version="0.1.0")


class ChatRequest(BaseModel):
    query: str


class ChatResponse(BaseModel):
    answer: str
    grounded: bool
    refused: bool
    sources: list


@app.on_event("startup")
def startup():
    init_db()


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.query.strip():
        raise HTTPException(400, "query must not be empty")
    result = answer_question(req.query)
    return ChatResponse(
        answer=result.text, grounded=result.grounded,
        refused=result.refused, sources=result.sources,
    )


@app.post("/ingest")
def ingest(jsonl_filename: str):
    """Ingest a pre-chunked .jsonl from data/processed/ (run src/ingest.py on the
    raw PDF first)."""
    path = Path("data/processed") / jsonl_filename
    if not path.exists():
        raise HTTPException(404, f"{path} not found — run ingest.py on the PDF first")
    ingest_processed_file(str(path))
    return {"status": "ok", "file": jsonl_filename}


@app.get("/health")
def health():
    return {"status": "ok"}

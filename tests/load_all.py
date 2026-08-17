import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.store import init_db, ingest_processed_file, build_index

init_db()
for spec in ["TS_23.501", "TS_23.502", "TS_24.501", "TS_38.331", "TS_38.401"]:
    ingest_processed_file(f"data/processed/{spec}.jsonl")

build_index()
print("All specs embedded and loaded into pgvector.")
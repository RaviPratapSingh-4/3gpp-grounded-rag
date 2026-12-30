# 3GPP Grounded RAG Chatbot

A retrieval-augmented chatbot grounded in 5G System 3GPP specifications, built for
near-zero hallucination: every answer is retrieved from actual spec clauses,
cited inline, and refused outright when retrieval confidence is too low.

## Knowledge base scope

| Spec            | Title                  | Role                                                   | Chunks          |
| --------------- | ---------------------- | ------------------------------------------------------ | --------------- |
| TS 23.501       | 5G System Architecture | Concepts/entities (AMF, SMF, UPF...)                   | 1,486           |
| TS 23.502       | 5GS Procedures         | End-to-end flows (registration, PDU session, handover) | 1,817           |
| TS 24.501       | 5G NAS protocol        | Message-level mobility/session management              | 2,195           |
| TS 38.331       | NR RRC protocol        | Radio-layer procedures                                 | 2,139           |
| TS 38.401       | NG-RAN architecture    | RAN-side architecture                                  | 244             |
| **Total** |                        |                                                        | **7,881** |

Layered on purpose: architecture → procedures → protocol detail. This lets the
bot answer a question like "walk me through 5G registration" with citations
spanning all three layers.

## Architecture

```
PDF spec ──ingest.py──► clause-aware chunks (.jsonl)
                              │
                        store.py (embed with MiniLM,
                              │   upsert into pgvector)
                              ▼
                        Postgres + pgvector (ivfflat index)
                              │
query ──► store.retrieve() ──┤ cosine similarity, top-k,
          (threshold gate)   │ confidence threshold
                              ▼
                        generate.py (Groq primary /
                              │      Gemini fallback,
                              │      strict grounding prompt,
                              │      groundedness check)
                              ▼
                    FastAPI (/chat) or Streamlit UI
```

### How hallucination is controlled (3 layers, not 1)

1. **Retrieval threshold** — if nothing clears `RETRIEVAL_THRESHOLD = 0.45`
   (cosine similarity), the system refuses to answer rather than guessing.
2. **Strict system prompt** — the LLM is instructed to answer only from
   provided context, cite `[spec §clause]` inline, and say so explicitly when
   context is insufficient.
3. **Post-hoc groundedness check** — after generation, we verify the answer's
   cited clause numbers actually appear in the retrieved context. If not, the
   answer is flagged `[Note: could not be verified — treat with caution]`
   rather than silently trusted.

Validated end-to-end against all 5 specs and against two refusal cases
(general knowledge, plausible-but-out-of-scope technical question) — see
**Sample Q&A** below.

## Setup

### 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Start Postgres with pgvector

```bash
docker run -d --name mavenir-pgvector -e POSTGRES_PASSWORD=postgres \
  -p 5432:5432 pgvector/pgvector:pg16
```

> If port 5432 is already in use by a local Postgres install, map to a
> different host port instead (e.g. `-p 5433:5432`) and update
> `DATABASE_URL` in `.env` to match.

(No Docker? Use a free-tier hosted Postgres with pgvector support, e.g. Neon or
Supabase, and skip straight to step 3 with that connection string.)

### 3. Configure environment

```bash
cp .env.example .env
```

Edit `.env`:

- `DATABASE_URL` — e.g. `postgresql://postgres:postgres@localhost:5432/postgres`
- `GROQ_API_KEY`, `GEMINI_API_KEY` — your own keys

> **Windows PowerShell users:** environment variables from `.env` don't
> persist across terminal windows automatically. Reload them in every new
> terminal before running the app:
>
> ```powershell
> Get-Content .env | ForEach-Object { if ($_ -match '(.+)=(.+)') { [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2]) } }
> ```

### 4. Place the spec PDFs

Put the 5 downloaded PDFs into `data/specs/` (not committed to git — see
`.gitignore`).

### 5. Chunk each spec

```bash
python3 src/ingest.py data/specs/ts_123501v180600p.pdf TS_23.501 Rel-18
python3 src/ingest.py data/specs/ts_123502v180600p.pdf TS_23.502 Rel-18
python3 src/ingest.py data/specs/ts_124501v180900p.pdf TS_24.501 Rel-18
python3 src/ingest.py data/specs/ts_138331v180400p.pdf TS_38.331 Rel-18
python3 src/ingest.py data/specs/ts_138401v180300p.pdf TS_38.401 Rel-18
```

Produces `data/processed/<spec_id>.jsonl` — clause-level chunks with metadata.

### 6. Embed, load, and index

```bash
python3 tests/load_all.py
```

Embeds every chunk (MiniLM, 384-dim), upserts into pgvector, then builds the
`ivfflat` similarity index **after** all data is loaded. (The index is built
after ingestion, not before — an `ivfflat` index trained on an empty table
produces degenerate clustering and silently drops valid results at query
time. See `store.build_index()`.)

### 7. Run

```bash
# API
uvicorn app.main:app --reload --port 8000

# UI (separate terminal)
streamlit run app/ui.py
```

Open `http://localhost:8501`, or hit the API directly:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "Walk me through the initial registration procedure"}'
```

## Sample Q&A (real output, ingested corpus)

**Q: What triggers an RRC connection re-establishment?**

> A UE-initiated RRC connection re-establishment is triggered when the UE is
> already in RRC_CONNECTED and AS security is active, with SRB2 configured
> and at least one DRB or multicast MRB set up... [TS 38.331 §5.3.7.1 – General]

Sources: TS_38.331 §5.3.8.2, §5.3.1.1, §5.3.7.1 (similarity 0.60–0.66) — **Grounded**

**Q: What is the capital of France?**

> I don't have sufficient grounding in the ingested 3GPP specs to answer this
> confidently... — **Refused (low retrieval confidence)**

**Q: What is the maximum uplink MCS index for PUSCH in LTE Cat-M1?**
(plausible-sounding, but out of the ingested 5G/NR scope)

> I don't have sufficient grounding... — **Refused (low retrieval confidence)**

These three cases demonstrate the core requirement: answers grounded in real
spec text with citations, and explicit refusal instead of fabrication when
the corpus doesn't cover the question.

## Design notes / trade-offs

- **Clause-aware chunking, not fixed windows** — 3GPP specs are numbered
  hierarchically; splitting mid-procedure destroys the ability to cite
  cleanly. Chunker detects clause headings via regex, merges undersized
  clauses upward, splits oversized ones on paragraph boundaries.
- **`ivfflat` index built post-ingestion** — building an approximate-NN index
  before data exists trains degenerate clusters. `init_db()` only creates
  the table/extension; `build_index()` runs once, after ingestion.
- **`ivfflat.probes = 10`** at query time — the default (1 probe) searches
  only one cluster, missing relevant chunks in adjacent clusters. Raising to
  10 gave materially better recall at negligible latency cost for this
  dataset size (~7,900 rows).
- **Groq primary / Gemini fallback** — low latency with a safety net on
  errors/rate-limits. Groq failures are logged explicitly (not swallowed)
  so provider-level issues are visible rather than silently masked by the
  fallback succeeding.
- **Refusal is a first-class outcome, not an edge case** — the `/chat`
  response schema includes `refused: bool` so callers/UI can distinguish "no
  answer, low confidence" from "here's an answer."
- **`RETRIEVAL_THRESHOLD = 0.45`** — empirically validated against all 5
  specs; real in-scope queries score 0.48–0.66, out-of-scope queries fall
  below threshold and correctly refuse.


## Scope & Roadmap

**Current scope:** 5 specs (TS 23.501, 23.502, 24.501, 38.331, 38.401),
covering 5G System architecture, procedures, NAS, RRC, and NG-RAN — enough to
answer cross-layer questions (e.g. registration flow spanning architecture,
procedure, and protocol) with full traceability. Extending to the full 3GPP
corpus is a matter of running the same ingestion pipeline against more PDFs;
no architectural changes required.

**Groundedness check:** currently a citation-overlap heuristic — verifies
that clause numbers cited in the answer actually appear in the retrieved
context. This catches fabricated citations cheaply and with no added latency.
A natural next step is an NLI-based entailment check for claim-level
verification, not just citation-level.

**Retrieval index:** uses `ivfflat` (approximate nearest-neighbor), the
standard production default in pgvector. For this corpus size (~8K vectors),
`hnsw` or exact search are also viable and could be swapped in with no
changes to the retrieval interface.

**Multi-turn conversation:** each query is currently handled independently.
Adding conversation memory (e.g. resolving "what about handover?" as a
follow-up) is a planned extension, not a current constraint of the
architecture.

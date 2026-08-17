"""
Generation layer. Hallucination control happens in THREE places, not one:
  1. Retrieval threshold (store.py) — don't even attempt an answer on weak matches.
  2. This strict system prompt — answer only from provided context, cite clauses,
     explicitly refuse when context is insufficient.
  3. Post-hoc groundedness check — verify the answer's claims trace back to the
     retrieved chunks before returning it to the user.
Groq is primary (low latency), Gemini is fallback on error/rate-limit — same
resilience pattern as Tollgate.
"""
import os
from dataclasses import dataclass

from groq import Groq
import google.generativeai as genai

from store import retrieve

GROQ_MODEL = "openai/gpt-oss-120b"      
GEMINI_MODEL = "gemini-flash-latest"    

SYSTEM_PROMPT = """You are a telecom standards assistant answering questions strictly \
from 3GPP specification excerpts provided as context. Rules:

1. Answer ONLY using the provided context. Do not use outside knowledge of 3GPP \
   or telecom systems, even if you believe you know the answer.
2. Every factual claim must cite its source clause inline, in the form \
   [<spec_id> §<clause_number>].
3. If the context does not contain enough information to answer confidently, say \
   so explicitly: "The provided specification excerpts don't cover this." Do not \
   guess or fill gaps with general knowledge.
4. If different chunks conflict, note the conflict rather than silently picking one.
5. Be precise and technical. This is for engineers, not a general audience."""


@dataclass
class Answer:
    text: str
    grounded: bool
    sources: list
    refused: bool


def build_context(chunks) -> str:
    return "\n\n".join(
        f"[{c['spec_id']} §{c['clause_number']} - {c['section_title']}]\n{c['text']}"
        for c in chunks
    )


def _call_groq(prompt: str) -> str:
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,  # low temp — we want faithful, not creative
    )
    return resp.choices[0].message.content


def _call_gemini(prompt: str) -> str:
    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    model = genai.GenerativeModel(GEMINI_MODEL, system_instruction=SYSTEM_PROMPT)
    resp = model.generate_content(prompt)
    return resp.text


def groundedness_check(answer_text: str, context: str) -> bool:
    """Cheap heuristic pass before an optional LLM-based check: does the answer
    reference at least one clause number that actually appears in the retrieved
    context? Catches the most common failure mode (fabricated citation)."""
    import re
    cited = set(re.findall(r"§([\d.A-Za-z]+)", answer_text))
    if not cited:
        return False
    available = set(re.findall(r"§([\d.A-Za-z]+)", context))
    return bool(cited & available)


def answer_question(query: str) -> Answer:
    chunks = retrieve(query)

    if not chunks:
        return Answer(
            text="I don't have sufficient grounding in the ingested 3GPP specs "
                 "to answer this confidently. Try rephrasing, or this may be "
                 "outside the ingested spec scope (TS 23.501/23.502/24.501/"
                 "38.331/38.401).",
            grounded=False,
            sources=[],
            refused=True,
        )

    context = build_context(chunks)
    prompt = f"Context:\n{context}\n\nQuestion: {query}"

    try:
        text = _call_groq(prompt)
    except Exception as e:
        print(f"[WARN] Groq call failed, falling back to Gemini: {type(e).__name__}: {e}")
        text = _call_gemini(prompt)

    grounded = groundedness_check(text, context)
    sources = [
        {"spec_id": c["spec_id"], "clause": c["clause_number"],
         "title": c["section_title"], "similarity": round(c["similarity"], 3)}
        for c in chunks
    ]

    if not grounded:
        text += ("\n\n[Note: this answer could not be verified against the cited "
                 "clauses — treat with caution and check the sources below.]")

    return Answer(text=text, grounded=grounded, sources=sources, refused=False)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import streamlit as st
from generate import answer_question
from store import init_db

st.set_page_config(page_title="3GPP Standards Assistant", page_icon="📡")
st.title("3GPP Standards Assistant")
st.caption(
    "RAG-grounded chatbot over 5G System specs (TS 23.501, 23.502, 24.501, "
    "38.331, 38.401). Answers are grounded in retrieved clauses; the bot "
    "refuses to answer when it isn't confident in the retrieval."
)

if "db_ready" not in st.session_state:
    init_db()
    st.session_state.db_ready = True

if "history" not in st.session_state:
    st.session_state.history = []

for role, content in st.session_state.history:
    with st.chat_message(role):
        st.markdown(content)

query = st.chat_input("Ask about a 5G procedure, e.g. 'Walk me through UE registration'")
if query:
    st.session_state.history.append(("user", query))
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating..."):
            result = answer_question(query)
        st.markdown(result.text)

        if result.sources:
            with st.expander(f"Sources ({len(result.sources)})"):
                for s in result.sources:
                    st.markdown(
                        f"- **{s['spec_id']} §{s['clause']}** — {s['title']} "
                        f"(similarity: {s['similarity']})"
                    )

        badge = " Grounded" if result.grounded and not result.refused else (
            " Refused (low retrieval confidence)" if result.refused else
            " Unverified citation"
        )
        st.caption(badge)

    st.session_state.history.append(("assistant", result.text))
    
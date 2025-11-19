# src/app.py
import streamlit as st
from pathlib import Path
import sys
import traceback

# ensure src dir is importable when running from project root
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from agent import build_retrieval_qa

st.set_page_config(page_title="Docs Assistant (Local LLM)", layout="wide")
st.title("📚 Docs Assistant — Local RAG")

# Load QA engine once
with st.spinner("Loading vectorstore and LLM (may take a minute on first run)..."):
    try:
        qa = build_retrieval_qa()
    except Exception as e:
        st.error("Failed to load QA engine. See error below.")
        st.exception(e)
        st.stop()

# session history stores tuples: (query, answer, docs)
if "history" not in st.session_state:
    st.session_state.history = []

def run_query(q: str):
    """Run the QA engine and append results to session history."""
    try:
        with st.spinner("Running QA..."):
            answer, docs = qa.run(q)
    except Exception as e:
        # store error message as answer so user sees something
        answer = f"Error running QA: {e}"
        docs = []
    st.session_state.history.append((q, answer, docs))
    return answer, docs

# Sidebar instructions + controls
st.sidebar.header("Instructions")
st.sidebar.markdown(
    """
1. Add `.txt` files to `data/sample_docs/` and re-run `python src/ingest.py` to update the index.  
2. This demo uses `flan-t5-small` locally — first run may download models.  
3. For better quality, replace the model or use a hosted LLM.
"""
)

st.sidebar.markdown("---")
if st.sidebar.button("Clear Conversation"):
    st.session_state.history = []
    st.sidebar.success("Conversation cleared")

# Main input area
query = st.text_input("Ask a question about the documents:", key="query_input")
col1, col2 = st.columns([3, 1])
with col2:
    if st.button("Ask") and query.strip():
        run_query(query.strip())
        st.rerun()

# Conversation display
st.markdown("## Conversation")
if not st.session_state.history:
    st.info("No questions asked yet. Try: 'How should salary missing values be handled?'")
else:
    for q, a, docs in reversed(st.session_state.history):
        st.markdown(f"**Q:** {q}")
        st.markdown(f"**A:** {a}")
        if docs:
            st.markdown("**Sources used:**")
            for d in docs:
                src = d.metadata.get("source", "unknown")
                snippet = d.page_content.strip().replace("\n", " ")
                if len(snippet) > 400:
                    snippet = snippet[:400].rstrip() + "..."
                st.markdown(f"- **{src}** — {snippet}")
        st.write("---")

# Footer: helpful debugging info (hidden behind expander)
with st.expander("Debug / Tips"):
    st.markdown(
        """
- To update knowledge: add/modify `.txt` files in `data/sample_docs/` and run `python src/ingest.py`.  
- If the model returns short or odd answers, try rephrasing the question or increase document coverage.  
- For interviews: show the "Sources used" list to prove grounding.
"""
    )
    if st.button("Show last traceback (if any)"):
        try:
            raise RuntimeError("No traceback stored")  # placeholder to keep button layout consistent
        except Exception as e:
            st.text(traceback.format_exc())

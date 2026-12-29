"""Run with python -m streamlit run app.py"""
import os
import streamlit as st
from rag import Library, read_pages, answer, ask_gemini, NO_ANSWER

st.set_page_config(page_title="QueryNest", page_icon="📚")
state = st.session_state
state.setdefault("chat", [])
state.setdefault("library", None)


@st.cache_resource
def load_encoder():
    from fastembed import TextEmbedding
    return TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")


def show_sources(refs):
    for p, score in refs:
        with st.expander(f"{p.file} · PDF page {p.page} · similarity {score:.2f}"):
            st.text(p.text)


with st.sidebar:
    st.header("Your documents")
    files = st.file_uploader("Select text PDFs", type=["pdf"], accept_multiple_files=True)
    if st.button("Index PDFs", type="primary", disabled=not files):
        state.library, state.chat = None, []
        pieces = []
        for i, f in enumerate(files, 1):
            try:
                chunks, missed = read_pages(f"{i} · {f.name}", f.getvalue())
                pieces.extend(chunks)
                if missed:
                    st.warning(f"{f.name} · skipped {missed} pages without text.")
            except Exception:
                st.error(f"Could not read {f.name}. Use unlocked, valid PDFs up to 300 pages.")
        if pieces:
            with st.spinner("Loading local model and indexing…"):
                try:
                    state.library = Library(pieces, load_encoder())
                except Exception as exc:
                    st.error(f"Indexing failed ({type(exc).__name__}). Check the model download and dependencies.")
        else:
            st.warning("No text extracted. Scanned pages need OCR first.")
    if state.library:
        st.caption(f"Active index · {len(state.library.pieces)} chunks")
        for name in dict.fromkeys(p.file for p in state.library.pieces):
            st.text(name)
    st.caption("Click Index PDFs again after changing files.")
    use_ai = st.toggle("Generate answers with Gemini")
    if use_ai:
        st.caption("Sends your question, selected passages and recent conversation to Google. API charges may apply.")
        key = st.text_input("Gemini API key", type="password") or os.getenv("GEMINI_API_KEY")
        model = st.text_input("Model ID", os.getenv("GEMINI_MODEL", "gemini-helium"))
    threshold = st.slider("Minimum cosine similarity", 0.0, 1.0, 0.30, 0.01)
    if st.button("Clear conversation"):
        state.chat = []
    if st.button("Forget index and chat"):
        state.library, state.chat = None, []

st.title("QueryNest")
st.caption("Search your PDFs locally or ask Gemini for answers with supporting quotes.")
if not state.library:
    st.info("Select PDFs in the sidebar, then click Index PDFs. Try the included examples first.")
    st.stop()

for q, msg, refs in state.chat:
    st.chat_message("user").write(q)
    with st.chat_message("assistant"):
        st.text(msg)
        show_sources(refs)

question = st.chat_input("Ask about a topic in your PDFs")
if question:
    if use_ai and (not key or not model.strip()):
        st.warning("Enter your Gemini key and model ID or switch off Gemini.")
        st.stop()
    # Expand short follow-ups only when the user refers back to the topic.
    import re
    query = question
    if state.chat and re.search(r"\b(it|its|that|this|those|they|them)\b", question.lower()):
        query = state.chat[-1][0] + " " + question
    hits = state.library.search(query, threshold)
    if use_ai:
        history = [(q, msg) for q, msg, refs in state.chat if refs and msg != "Matching passages"]
        try:
            msg, refs = answer(question, hits, history,
                               lambda data: ask_gemini(key, model.strip(), data))
        except Exception as exc:
            st.error(f"Gemini request failed ({type(exc).__name__}). Check key, model, quota and network. Local search still works.")
            st.stop()
    else:
        msg, refs = ("Matching passages" if hits else NO_ANSWER), hits
    state.chat.append((question, msg, refs))
    st.rerun()

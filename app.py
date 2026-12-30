"""QueryNest · run with python -m streamlit run app.py"""
import base64
import os
import re
from pathlib import Path
from html import escape

import streamlit as st
from rag import Library, read_pages, answer, ask_gemini, NO_ANSWER

st.set_page_config(page_title="QueryNest", page_icon=":material/auto_stories:", layout="wide")
s = st.session_state
for field, initial in dict(chat=[], library=None, demo=False, picker=0, pages=0).items():
    s.setdefault(field, initial)

st.html("""
<style>
.stMainBlockContainer{max-width:1020px;padding-top:4.8rem;padding-bottom:6rem}
[data-testid=stSidebar]{background:light-dark(#f4f6f9,#161e2b)}
[data-testid=stSidebarUserContent]{padding-top:1.1rem}
.stButton button, .stFileUploader section{border-radius:13px}
.stButton button[kind=primary],.stButton button[data-testid=stBaseButton-primary]{
background:#225b50;color:white;border-color:#225b50}
.stButton button:disabled{opacity:.5}.stButton button:hover{border-color:#408e78}
.qbrand img{width:38px;height:38px}.qbrand{display:flex;align-items:center;gap:11px;font:bold 25px system-ui;letter-spacing:-1px;margin:0 0 16px}
.qhero{background:#102e31;color:#f7faf5;border-radius:22px;padding:clamp(22px,4vw,46px);
position:relative;overflow:hidden;isolation:isolate}
.qhero img{position:absolute;width:36%;right:-2%;top:50%;transform:translateY(-50%);z-index:-1}
.qhero header{position:static;color:#abdfbf;letter-spacing:2px;font:600 11px system-ui}
.qhero h1{color:#fff;padding:15px 0 10px;font:500 clamp(30px,3.6vw,50px)/1.07 Georgia;letter-spacing:-1.4px}
.qhero p{font:16px/1.55 system-ui;color:#d5e7e3;margin:0;max-width:65%}
.qstats{display:flex;gap:12px;margin:0 0 6px}
.qstats div{flex:1;border:1px solid #859a993d;border-radius:14px;padding:14px 17px}
.qstats b{display:block;font:600 24px system-ui}
.qstats span,.qtag{font:600 11px system-ui;letter-spacing:1.3px;opacity:.8}
.qtag{margin:12px 0 0}
.qquote{border-left:3px solid #60ad95;padding:4px 14px;line-height:1.65;overflow-wrap:anywhere}
.qfile{font-size:14px;overflow-wrap:anywhere;margin:5px 0}
.stChatMessage{border-radius:16px}
@media(max-width:700px){.qhero img{display:none}.qhero p{max-width:100%}.qstats div{padding:10px}.qstats{gap:6px}}
</style>""")

def artwork(html):
    # Use an image for the two fixed SVGs so Streamlit preserves the artwork.
    def image(match):
        svg = match.group().replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
        encoded = base64.b64encode(svg.encode()).decode()
        return f'<img alt="" src="data:image/svg+xml;base64,{encoded}">'
    return re.sub(r"<svg .*?</svg>", image, html, flags=re.S)


BRAND = """<div class="qbrand"><svg width="38" height="38" viewBox="0 0 40 40">
<rect width="40" height="40" rx="12" fill="#184f47"/>
<path d="M10 11v13l10 5 10-5V11L20 16z M20 16v13" fill="none" stroke="#bdf3cf" stroke-linejoin="round" stroke-width="2"/>
<circle cx="20" cy="9" r="3" fill="#f4c477"/></svg>QueryNest</div>"""


@st.cache_resource
def load_encoder():
    from fastembed import TextEmbedding
    return TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")


def index(documents, demo=False):
    pieces, count = [], 0
    with st.spinner("Reading pages and building the search index…"):
        for i, (name, data) in enumerate(documents, 1):
            try:
                chunks, skipped = read_pages(f"{i} · {name}", data)
            except Exception:
                st.warning(f"Could not read {name}. Use unlocked PDFs up to 300 pages.")
                continue
            count += len({p.page for p in chunks})
            pieces.extend(chunks)
            if skipped:
                st.warning(f"{name} · {skipped} pages without text skipped.")
        if not pieces:
            st.error("No readable text. Scans need OCR first.")
            return
        try:
            library = Library(pieces, load_encoder())
        except Exception as error:
            st.error(f"Could not build index ({type(error).__name__}). Check model download and network.")
            return
        s.library, s.chat, s.pages, s.demo = library, [], count, demo


def forget():
    s.library, s.chat, s.demo, s.pages = None, [], False, 0
    s.picker += 1


def display(q, msg, refs):
    with st.chat_message("user", avatar=":material/person:"):
        st.text(q)
    with st.chat_message("assistant", avatar=":material/auto_stories:"):
        st.text(msg)
        for i, (p, score) in enumerate(refs, 1):
            with st.expander(f"Source {i}  ·  PDF page {p.page}  ·  Similarity {score:.2f}",
                             expanded=i == 1):
                st.text(p.file)
                st.html(f'<div class="qquote">{escape(p.text)}</div>')


with st.sidebar:
    st.html(artwork(BRAND))
    st.subheader("Documents")
    files = st.file_uploader("Upload text PDFs", type=["pdf"], accept_multiple_files=True,
                             key=f"upload{s.picker}", label_visibility="collapsed")
    if st.button("Index PDFs", type="primary", icon=":material/add_circle:",
                 width="stretch", disabled=not files):
        index((f.name, f.getvalue()) for f in files)
    st.caption("Re-index after changing files. Uploaded PDFs are processed on the app server.")
    st.divider()
    ai = st.toggle("Gemini answers")
    if ai:
        st.caption("Sends questions, excerpts and recent chat to Google. API charges may apply.")
        key = st.text_input("Gemini API key", type="password") or os.getenv("GEMINI_API_KEY")
        model = st.text_input("Model ID", os.getenv("GEMINI_MODEL", "gemini-helium"))
    else:
        st.caption("Search shows the original passages. No API key needed.")
    with st.expander("Search settings"):
        cutoff = st.slider("Minimum cosine similarity", 0., 1., .30, .01)
        st.caption("Lower the cutoff for more matches. Higher values filter weak matches.")
    if s.library:
        st.button("Clear conversation", on_click=lambda: s.update(chat=[]), width="stretch")
        st.button("Remove documents and chat", on_click=forget, width="stretch")

if not s.library:
    st.html(artwork("""
    <div class="qhero"><header>QUERYNEST &nbsp; / &nbsp; PDF SEARCH</header>
    <h1>Ask your documents.</h1>
    <p>Find a passage across multiple PDFs and check the exact page behind each answer.</p>
    <svg viewBox="0 0 300 260" fill="none" aria-hidden="true">
    <circle cx="157" cy="130" r="117" stroke="#39605d"/>
    <circle cx="157" cy="130" r="95" stroke="#39605d"/>
    <g transform="rotate(13 155 130)">
    <rect x="92" y="49" width="122" height="157" rx="12" fill="#478775"/>
    <rect x="78" y="59" width="122" height="157" rx="12" fill="#a8d6be"/>
    <rect x="64" y="69" width="122" height="157" rx="12" fill="#fff9eb"/>
    <path d="M84 104h56M84 124h79M84 144h66M84 164h59M84 184h34" stroke="#315f54" stroke-width="6" stroke-linecap="round"/>
    <circle cx="172" cy="156" r="34" fill="#f5ce87" fill-opacity=".7" stroke="#153a39" stroke-width="8"/>
    <path d="M197 179l34 31" stroke="#f5ce87" stroke-width="13" stroke-linecap="round"/></g></svg></div>"""))
    st.subheader("Try a question")
    st.caption("Explore two sample PDFs on mechanics and circuits, or upload your own using the sidebar.")
    sample = st.button("Open sample PDFs", icon=":material/auto_stories:", type="primary")
    if sample:
        folder = Path(__file__).parent / "examples"
        index(((p.name, p.read_bytes()) for p in sorted(folder.glob("*.pdf"))), True)
        if s.library:
            st.rerun()
    else:
        st.html('<div class="qtag">SAMPLE QUESTIONS</div>')
        st.markdown("• What does the work-energy theorem state?\n\n• Where does a capacitor store energy?")
    st.stop()

names = list(dict.fromkeys(p.file for p in s.library.pieces))
st.html('<div class="qtag">QUERYNEST &nbsp; / &nbsp; ' + ("GEMINI ANSWERS" if ai else "PASSAGE SEARCH") + '</div>')
st.title("Sample library" if s.demo else "Your library")
stats = [(len(names), "FILES"), (s.pages, "TEXT PAGES"), (len(s.library.pieces), "CHUNKS")]
st.html('<div class="qstats">' + ''.join(f'<div><b>{n}</b><span>{label}</span></div>'
        for n, label in stats) + '</div>')
with st.expander("Indexed documents"):
    for name in names:
        st.text(name)
for turn in s.chat:
    display(*turn)
question = st.chat_input("Ask a question about your PDFs")
if not s.chat:
    st.html('<div class="qtag">TRY A QUESTION</div>')
    prompts = (["What does the work-energy theorem state?", "Where does a capacitor store energy?"]
               if s.demo else [f"What is {Path(name.split(' · ',1)[1]).stem.replace('_',' ')} about?"
                               for name in names[:3]])
    for i, prompt in enumerate(prompts):
        if st.button(prompt, key=f"q{i}", icon=":material/north_east:", width="stretch"):
            question = prompt
if question:
    if ai and (not key or not model.strip()):
        st.warning("Enter your Gemini key and model ID or switch off Gemini.")
        st.stop()
    # Expand short follow-ups only when the user refers back to the topic.
    query = question
    if s.chat and re.search(r"\b(it|its|that|this|those|they|them)\b", question.lower()):
        query = s.chat[-1][0] + " " + question
    hits = s.library.search(query, cutoff)
    if ai:
        history = [(q, msg) for q, msg, refs in s.chat if refs and msg != "Matching passages"]
        try:
            with st.spinner("Checking the source passages…"):
                msg, refs = answer(question, hits, history,
                               lambda data: ask_gemini(key, model.strip(), data))
        except Exception as exc:
            st.error(f"Gemini request failed ({type(exc).__name__}). Check key, model, quota and network. Local search still works.")
            st.stop()
    else:
        msg, refs = ("Matching passages" if hits else NO_ANSWER), hits
    s.chat.append((question, msg, refs))
    st.rerun()

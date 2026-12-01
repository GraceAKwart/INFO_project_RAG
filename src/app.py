"""
NutritionRAG - web interface (Streamlit), styled with a clean green "nutrition" look.

Run (project root, venv active, key set with: export LLM_API_KEY=your-key-here):
    pip install streamlit
    streamlit run src/app.py
Run it from the project root so the theme in .streamlit/config.toml and the data/ folder are found.
"""
import html
import os

import streamlit as st

from rag import answer_question, make_hosted_chat, NOT_FOUND_TEXT
from retrieval import Retriever, pages

MODEL = "gemini-3.1-flash-lite"
EXAMPLES = [
    "What HbA1c range defines prediabetes?",
    "Did time-restricted eating improve weight loss compared with calorie restriction alone?",
    "How does the Mediterranean diet affect liver fat in NAFLD?",
    "What is the glycemic index of white rice?",   # not in the corpus: should say 'not found'
]

st.set_page_config(page_title="NutritionRAG", page_icon="🥗", layout="centered")

st.markdown("""
<style>
  :root { --green:#2F7D4F; --deep:#1F5E3B; --leaf:#EEF4EC; --cream:#FAF7F0; --orange:#E58A2B; --ink:#22332A; --muted:#5F7366; }
  .block-container { max-width: 820px; padding-top: 1.5rem; }
  .hero { background: linear-gradient(135deg, #1F5E3B 0%, #2F7D4F 60%, #6FAE7C 100%);
          color: #fff; padding: 1.6rem 1.8rem; border-radius: 18px; margin-bottom: 1.2rem; }
  .hero h1 { color:#fff; margin:0; font-size: 2rem; letter-spacing: .2px; }
  .hero p { color:#E6F2E9; margin:.4rem 0 0; font-size: .98rem; }
  .pill { display:inline-block; background:#FFFFFF22; border:1px solid #FFFFFF55; color:#fff;
          padding:.15rem .7rem; border-radius:999px; font-size:.78rem; margin:.7rem .4rem 0 0; }
  h2, h3 { color: var(--deep) !important; }
  div[data-testid="stVerticalBlockBorderWrapper"] { border-color:#D5E4D6 !important; background:#FFFFFF; border-radius:14px; }
  .src { background: var(--leaf); border-left: 5px solid var(--green); border-radius: 10px;
         padding:.7rem .9rem; margin:.5rem 0; color: var(--ink); font-size:.92rem; }
  .src b { color: var(--deep); }
  .src span { color: var(--muted); font-size:.82rem; }
  .passage { border-left:3px solid #CFE0D2; padding:.2rem .8rem; margin:.5rem 0 .9rem; color:var(--ink); font-size:.9rem; }
  .notfound { background:#FFF3E3; border-left:5px solid var(--orange); padding:.9rem 1rem; border-radius:10px; color:#5A3A12; }
  .meta { color: var(--muted); font-size:.8rem; margin-top:.6rem; }
  .disclaimer { color: var(--muted); font-size:.78rem; text-align:center; margin-top:2rem; }
  section[data-testid="stSidebar"] { background: var(--leaf); }
  .stButton > button { border-radius: 10px; border:1px solid #BFD7C4; background:#fff; color:var(--deep); text-align:left; }
  .stButton > button:hover { border-color: var(--green); color: var(--green); }
  .stTextInput input { border-radius: 12px; border:1.5px solid #BFD7C4; padding:.7rem .9rem; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🥗 NutritionRAG</h1>
  <p>Evidence-based answers on diabetes, metabolic syndrome, fatty liver and heart health,
  drawn only from 14 peer-reviewed papers and cited back to them.</p>
  <span class="pill">14 papers</span><span class="pill">Cited answers</span><span class="pill">Says "not found" when unsure</span>
</div>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the search index (first time only)...")
def load_retriever():
    return Retriever()


@st.cache_resource
def load_chat():
    key = os.environ.get("LLM_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not key:
        st.error("No API key found. Stop the app, run:  export LLM_API_KEY=your-key-here  and start again.")
        st.stop()
    return make_hosted_chat("gemini", key)


with st.sidebar:
    st.markdown("### Settings")
    method = st.radio("Retrieval method", ["hybrid", "bm25", "dense"],
                      help="hybrid = keyword + meaning search combined")
    k = st.slider("Passages sent to the model", 3, 10, 8)
    st.markdown("### Try an example")
    for i, ex in enumerate(EXAMPLES):
        if st.button(ex, key=f"ex{i}", use_container_width=True):
            st.session_state["q"] = ex

question = st.text_input("Ask a question", key="q", placeholder="e.g. What HbA1c value defines prediabetes?")

if question:
    retriever = load_retriever()
    with st.spinner("Searching the papers and writing the answer..."):
        try:
            res = answer_question(question, retriever, method, k, MODEL, 0.0, chat=load_chat())
        except (Exception, SystemExit) as e:
            st.error(f"The answer model failed ({e}). Try again in a minute.")
            st.stop()

    st.markdown("### Answer")
    with st.container(border=True):
        if res["not_found"]:
            st.markdown(f'<div class="notfound"><b>{html.escape(NOT_FOUND_TEXT)}</b><br>'
                        'The 14 papers in this system do not cover that question.</div>', unsafe_allow_html=True)
        else:
            st.markdown(res["answer"])
            if res["warning"]:
                st.caption(res["warning"])
    if not res["not_found"]:
        st.markdown("### Sources")
        seen = set()
        for n in res["cited"]:
            c = res["hits"][n - 1]["chunk"]
            if c["paper_id"] not in seen and c.get("citation"):
                seen.add(c["paper_id"])
                st.markdown(f'<div class="src"><b>[{n}] {html.escape(c["label"])}</b> '
                            f'<span>({html.escape(c["paper_type"])})</span><br>{html.escape(c["citation"])}</div>',
                            unsafe_allow_html=True)

    with st.expander(f"Retrieved passages ({len(res['hits'])})"):
        for h in res["hits"]:
            c = h["chunk"]
            text = c["text"][:700] + ("..." if len(c["text"]) > 700 else "")
            st.markdown(f"**[{h['rank']}] {c['label']}** · {pages(c)}")
            st.markdown(f'<div class="passage">{html.escape(text)}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="meta">retrieval {res["t_retrieve"]:.1f}s · model {res["t_generate"]:.1f}s · '
                f'{method} · {MODEL}</div>', unsafe_allow_html=True)

st.markdown('<div class="disclaimer">Educational use only. Not medical advice. '
            'Answers come only from the 14 papers in the knowledge base.</div>', unsafe_allow_html=True)

# streamlit_app.py
import streamlit as st, io, re
from typing import List
from PyPDF2 import PdfReader
from sklearn.neighbors import NearestNeighbors
from sentence_transformers import SentenceTransformer
import numpy as np, os, textwrap, uuid
try:
    from openai import OpenAI
    OPENAI = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
except Exception:
    OPENAI = None

st.set_page_config(page_title="PDF StudyMate", page_icon="📚")
st.title("📚 Conversational Q&A from Academic PDFs")

@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")
EMB = load_embedder()

def clean_text(t:str)->str:
    t = re.sub(r"\s+", " ", t)
    return t.strip()

def pdf_to_texts(file)->List[str]:
    reader = PdfReader(file)
    pages = [clean_text(p.extract_text() or "") for p in reader.pages]
    return [p for p in pages if p]

def chunk(text:str, size=800, overlap=120)->List[str]:
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        seg = words[i:i+size]
        chunks.append(" ".join(seg))
        i += max(1, size - overlap)
    return chunks

def build_index(docs:List[str]):
    emb = EMB.encode(docs, convert_to_numpy=True, show_progress_bar=False)
    nn = NearestNeighbors(n_neighbors=min(5, len(docs)), metric="cosine").fit(emb)
    return nn, emb

def retrieve(q:str, nn, emb, docs:List[str], k=5):
    qv = EMB.encode([q], convert_to_numpy=True)
    d, idx = nn.kneighbors(qv, n_neighbors=min(k, len(docs)))
    return [docs[i] for i in idx[0]]

def synthesize(question:str, contexts:List[str])->str:
    context = "\n\n".join(contexts)
    sys = "You are a helpful study assistant. Cite lines; be concise."
    prompt = f"Question: {question}\n\nContext:\n{context}\n\nAnswer clearly with citations."
    if OPENAI:
        resp = OPENAI.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role":"system","content":sys},
                                           {"role":"user","content":prompt}], temperature=0.2)
        return resp.choices[0].message.content.strip()
    # Fallback extractive summary if no API:
    summary = textwrap.shorten(context.replace("\n"," "), width=900, placeholder=" …")
    return f"(Local summary) {summary}"

with st.sidebar:
    st.markdown("### Upload PDFs")
    files = st.file_uploader("Drop academic PDFs", type=["pdf"], accept_multiple_files=True)
    temp_store = st.checkbox("Keep vectors in memory", value=True)

if "docs" not in st.session_state:
    st.session_state.docs, st.session_state.nn, st.session_state.emb = [], None, None

if files:
    all_text = []
    for f in files:
        texts = pdf_to_texts(io.BytesIO(f.read()))
        for t in texts: all_text.extend(chunk(t))
    st.session_state.docs = all_text
    st.session_state.nn, st.session_state.emb = build_index(all_text)
    st.success(f"Indexed {len(all_text)} chunks from {len(files)} PDF(s).")

q = st.chat_input("Ask anything about your uploaded study materials…")
if q and st.session_state.nn:
    with st.chat_message("user"): st.write(q)
    hits = retrieve(q, st.session_state.nn, st.session_state.emb, st.session_state.docs)
    ans = synthesize(q, hits)
    with st.chat_message("assistant"):
        st.write(ans)
        with st.expander("Top retrieved passages"):
            for i, h in enumerate(hits, 1): st.markdown(f"**{i}.** {h}")

# streamlit_interface.py
import streamlit as st, os, io, re
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import faiss, numpy as np

st.set_page_config(page_title="StudyMate Q&A", page_icon="📚")
st.title("📚 StudyMate – Ask Your Documents")

# -------- Embedder & FAISS --------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")
EMB = load_model()

def clean_text(t): return re.sub(r"\s+", " ", t.strip())

def pdf_to_chunks(file, size=800, overlap=100):
    reader = PdfReader(file)
    text = " ".join([clean_text(p.extract_text() or "") for p in reader.pages])
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunks.append(" ".join(words[i:i+size]))
        i += max(1, size - overlap)
    return chunks

def build_faiss(chunks):
    X = EMB.encode(chunks, convert_to_numpy=True)
    index = faiss.IndexFlatL2(X.shape[1])
    index.add(X)
    return index, chunks

def retrieve(query, index, chunks, k=5):
    qv = EMB.encode([query], convert_to_numpy=True)
    D, I = index.search(qv, k)
    return [chunks[i] for i in I[0]]

# -------- Sidebar Upload --------
with st.sidebar:
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    build = st.button("Process Documents")

if "faiss" not in st.session_state:
    st.session_state.faiss = None
    st.session_state.chunks = []

if build and files:
    all_chunks = []
    for f in files:
        all_chunks.extend(pdf_to_chunks(io.BytesIO(f.read())))
    st.session_state.faiss, st.session_state.chunks = build_faiss(all_chunks)
    st.success(f"Processed {len(all_chunks)} chunks.")

# -------- Chat Interface --------
query = st.text_input("Ask a question about your documents:")
if query and st.session_state.faiss:
    hits = retrieve(query, st.


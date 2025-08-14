# semantic_search_faiss.py
import faiss, numpy as np
from sentence_transformers import SentenceTransformer
import os, pickle

# -------- CONFIG --------
CHUNKS_FILE = "chunks.txt"       # text chunks file
INDEX_FILE = "faiss_index.bin"   # saved FAISS index
EMB_FILE = "embeddings.pkl"      # embeddings + chunks
MODEL_NAME = "all-MiniLM-L6-v2"  # embedding model
TOP_K = 5                        # number of results

# Load embedding model
model = SentenceTransformer(MODEL_NAME)

def load_chunks(path: str):
    """Load text chunks from file."""
    with open(path, "r", encoding="utf-8") as f:
        chunks = [c.strip() for c in f.read().split("\n---\n") if c.strip()]
    return chunks

def build_faiss_index(chunks):
    """Create FAISS index from chunk embeddings."""
    embeddings = model.encode(chunks, convert_to_numpy=True, show_progress_bar=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index, embeddings

def save_index(index, embeddings, chunks):
    """Save FAISS index and embeddings."""
    faiss.write_index(index, INDEX_FILE)
    with open(EMB_FILE, "wb") as f:
        pickle.dump({"chunks": chunks, "embeddings": embeddings}, f)

def load_index():
    """Load FAISS index and embeddings."""
    index = faiss.read_index(INDEX_FILE)
    with open(EMB_FILE, "rb") as f:
        data = pickle.load(f)
    return index, data["embeddings"], data["chunks"]

def semantic_search(query: str, index, chunks):
    """Retrieve most relevant chunks for a query."""
    q_emb = model.encode([query], convert_to_numpy=True)
    D, I = index.search(q_emb, TOP_K)
    return [(chunks[i], D[0][n]) for n, i in enumerate(I[0])]

if __name__ == "__main__":
    if not os.path.exists(INDEX_FILE):
        print("Building FAISS index...")
        chunks = load_chunks(CHUNKS_FILE)
        index, embeddings = build_faiss_index(chunks)
        save_index(index, embeddings, chunks)
    index, emb, chunks = load_index()

    while True:
        q = input("\nAsk a question (o

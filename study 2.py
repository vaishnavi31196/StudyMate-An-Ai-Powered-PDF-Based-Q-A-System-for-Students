# pdf_text_extraction.py
import fitz, os, re, glob
from typing import List

# -------- CONFIG --------
PDF_FOLDER = "pdfs"           # folder containing PDFs
CHUNK_SIZE = 800              # words per chunk
CHUNK_OVERLAP = 100           # overlapping words
OUTPUT_FILE = "chunks.txt"    # where to save chunks

def clean_text(text: str) -> str:
    """Remove extra spaces, line breaks, and artifacts."""
    text = re.sub(r'-\n', '', text)              # join hyphenated words
    text = re.sub(r'\n+', ' ', text)             # remove newlines
    text = re.sub(r'\s+', ' ', text)             # normalize spaces
    return text.strip()

def extract_text_from_pdf(path: str) -> str:
    """Extracts text from a PDF using PyMuPDF."""
    doc = fitz.open(path)
    text_parts = []
    for page in doc:
        text_parts.append(page.get_text("text", flags=1+2+8))  # preserve ligatures
    doc.close()
    return clean_text(" ".join(text_parts))

def chunk_text(text: str, size: int, overlap: int) -> List[str]:
    """Split text into overlapping chunks for NLP tasks."""
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunk = words[i:i+size]
        chunks.append(" ".join(chunk))
        i += max(1, size - overlap)
    return chunks

def process_pdfs(folder: str) -> List[str]:
    """Extract and chunk text from all PDFs in folder."""
    all_chunks = []
    for pdf_file in glob.glob(os.path.join(folder, "*.pdf")):
        print(f"Processing: {os.path.basename(pdf_file)}")
        text = extract_text_from_pdf(pdf_file)
        chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
        all_chunks.extend(chunks)
    return all_chunks

if __name__ == "__main__":
    chunks = process_pdfs(PDF_FOLDER)
    print(f"Extracted {len(chunks)} chunks from {PDF_FOLDER}")
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(c + "\n---\n")
    print(f"Chunks saved to {OUTPUT_FILE}")

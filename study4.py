# watsonx_answer_gen.py
import os, json
from ibm_watsonx_ai.foundation_models import Model
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as Params

# -------- CONFIG --------
MODEL_ID = "mistralai/mixtral-8x7b-instruct-v01-q"
API_KEY = os.getenv("WATSONX_API_KEY")   # set your key in environment
PROJECT_ID = os.getenv("WATSONX_PROJECT_ID")  # your Watsonx project ID
TOP_K_CHUNKS = 5                         # number of retrieved chunks
TEMPERATURE = 0.2                        # low for factual answers

def load_chunks(file="chunks.txt"):
    """Load text chunks from file."""
    with open(file, "r", encoding="utf-8") as f:
        return [c.strip() for c in f.read().split("\n---\n") if c.strip()]

def retrieve_mock(query, chunks, k=TOP_K_CHUNKS):
    """Mock retrieval for demo; replace with FAISS search."""
    return chunks[:k]

def init_model():
    """Initialize Watsonx model."""
    return Model(
        model_id=MODEL_ID,
        params={
            Params.MAX_NEW_TOKENS: 500,
            Params.TEMPERATURE: TEMPERATURE,
            Params.REPETITION_PENALTY: 1.0,
        },
        credentials={"apikey": API_KEY, "url": "https://us-south.ml.cloud.ibm.com"},
        project_id=PROJECT_ID
    )

def build_prompt(question, contexts):
    """Create a grounded prompt for LLM."""
    joined = "\n\n".join(contexts)
    sys = (
        "You are a knowledgeable academic assistant. "
        "Use only the provided context to answer. Cite sources if possible."
    )
    return f"{sys}\n\nContext:\n{joined}\n\nQuestion: {question

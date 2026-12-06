import os
import faiss
import numpy as np
import pandas as pd
import requests
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable is not set.")

EMBED_MODEL = "gemini-embedding-001"
EMBED_ENDPOINT = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"{EMBED_MODEL}:embedContent?key={GEMINI_API_KEY}"
)

GEN_MODEL = "gemini-3.5-flash-lite"
GEN_ENDPOINT = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEN_MODEL}:generateContent?key={GEMINI_API_KEY}"
)

# Load FAQ CSV
df = pd.read_csv("improved_faq-1.csv")
questions = df["Question"].astype(str).tolist()
answers = df["Answer"].astype(str).tolist()


def get_embedding(text: str) -> np.ndarray:
    payload = {
        "content": {"parts": [{"text": text}]},
        "outputDimensionality": 768,
    }
    resp = requests.post(EMBED_ENDPOINT, json=payload, timeout=30)
    if not resp.ok:
        raise HTTPException(
            status_code=502,
            detail=f"Gemini Embedding error ({resp.status_code}): {resp.text}",
        )
    values = resp.json()["embedding"]["values"]
    vec = np.array(values, dtype="float32")
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


# Build FAISS index in memory (uses < 10 MB RAM instead of PyTorch)
embeddings = np.vstack([get_embedding(q) for q in questions]).astype("float32")
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)


def generate_gemini_answer(query: str) -> str:
    prompt = (
        "You are a helpful medical and wellness FAQ assistant. "
        f"Answer this user query concisely and clearly: '{query}'"
    )
    payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    resp = requests.post(GEN_ENDPOINT, json=payload, timeout=30)
    if not resp.ok:
        raise HTTPException(
            status_code=502,
            detail=f"Gemini API error ({resp.status_code}): {resp.text}",
        )
    return (
        resp.json()
        .get("candidates", [{}])[0]
        .get("content", {})
        .get("parts", [{}])[0]
        .get("text", "Sorry, I couldn't generate an answer right now.")
    ).strip()


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.api_route("/", methods=["GET", "HEAD"])
def read_root():
    return {"message": "Welcome to the Medical FAQ Chatbot API!"}


@app.get("/faq/")
def get_faq_answer(query: str, threshold: float = 0.75):
    q_vec = get_embedding(query).reshape(1, -1)
    scores, indices = index.search(q_vec, k=1)
    best_score = float(scores[0][0])
    best_idx = int(indices[0][0])

    if best_score >= threshold:
        return {
            "question": questions[best_idx],
            "answer": answers[best_idx],
            "similarity": round(best_score, 4),
            "source": "faq_index",
        }

    return {
        "question": query,
        "answer": generate_gemini_answer(query),
        "similarity": round(best_score, 4),
        "source": "gemini_fallback",
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
import os
import time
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

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "improved_faq-1.csv")
EMB_CACHE_PATH = os.path.join(BASE_DIR, "faq_embeddings.npy")

EMBED_MODEL = "gemini-embedding-001"
EMBED_ENDPOINT = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"{EMBED_MODEL}:embedContent?key={GEMINI_API_KEY}"
)
BATCH_EMBED_ENDPOINT = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"{EMBED_MODEL}:batchEmbedContents?key={GEMINI_API_KEY}"
)

GEN_MODEL = "gemini-3.5-flash-lite"
GEN_ENDPOINT = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEN_MODEL}:generateContent?key={GEMINI_API_KEY}"
)

df = pd.read_csv(CSV_PATH)
questions = df["Question"].astype(str).tolist()
answers = df["Answer"].astype(str).tolist()


def normalize_vec(values: list[float]) -> np.ndarray:
    vec = np.array(values, dtype="float32")
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def post_with_retry(url: str, payload: dict, max_retries: int = 4) -> dict:
    for attempt in range(max_retries):
        resp = requests.post(url, json=payload, timeout=30)
        if resp.status_code == 429 and attempt < max_retries - 1:
            time.sleep(15 * (attempt + 1))
            continue
        if not resp.ok:
            raise RuntimeError(f"Gemini API error ({resp.status_code}): {resp.text}")
        return resp.json()
    raise RuntimeError("Exceeded retry attempts for Gemini API.")


def get_embedding(text: str) -> np.ndarray:
    payload = {
        "content": {"parts": [{"text": text}]},
        "outputDimensionality": 768,
    }
    data = post_with_retry(EMBED_ENDPOINT, payload)
    return normalize_vec(data["embedding"]["values"])


def embed_texts_batched(texts: list[str], batch_size: int = 50) -> np.ndarray:
    vecs = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        payload = {
            "requests": [
                {
                    "model": f"models/{EMBED_MODEL}",
                    "content": {"parts": [{"text": t}]},
                    "outputDimensionality": 768,
                }
                for t in chunk
            ]
        }
        data = post_with_retry(BATCH_EMBED_ENDPOINT, payload)
        for item in data["embeddings"]:
            vecs.append(normalize_vec(item["values"]))
        if i + batch_size < len(texts):
            time.sleep(1.0)
    return np.vstack(vecs).astype("float32")


if os.path.exists(EMB_CACHE_PATH):
    embeddings = np.load(EMB_CACHE_PATH).astype("float32")
    if embeddings.shape[0] != len(questions):
        embeddings = embed_texts_batched(questions)
        np.save(EMB_CACHE_PATH, embeddings)
else:
    embeddings = embed_texts_batched(questions)
    np.save(EMB_CACHE_PATH, embeddings)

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
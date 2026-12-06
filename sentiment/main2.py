import json
import os
import re
import gdown
import numpy as np
import requests
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable is not set.")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TAGS_ID = "1RjVrY91Zt7tRpb9MplE6fRJ5drSTFlf6"
TAGS_PATH = os.path.join(BASE_DIR, "save_tags.json")
TAG_EMB_CACHE = os.path.join(BASE_DIR, "gemini_tag_embeddings.npz")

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

CATEGORIES = ("positive", "negative", "neutral")

NEUTRAL_KEYWORDS_PATTERN = re.compile(
    r"\b("
    r"normal|basic|average|fine|okay|decent|standard|ordinary|"
    r"regular|common|nothing|usual|necessary|general|typical|neutral"
    r")\b",
    flags=re.IGNORECASE,
)

if not os.path.exists(TAGS_PATH):
    gdown.download(
        f"https://drive.google.com/uc?export=download&id={TAGS_ID}",
        TAGS_PATH,
        quiet=False,
    )

with open(TAGS_PATH, "r", encoding="utf-8") as f:
    tags = json.load(f)


def normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def get_embedding(text: str) -> np.ndarray:
    payload = {
        "content": {"parts": [{"text": text}]},
        "outputDimensionality": 384,
    }
    resp = requests.post(EMBED_ENDPOINT, json=payload, timeout=30)
    if not resp.ok:
        raise HTTPException(
            status_code=502, detail=f"Gemini Embedding error: {resp.text}"
        )
    data = resp.json()
    values = data.get("embedding", {}).get("values")
    if not values:
        raise HTTPException(
            status_code=502, detail="Gemini Embedding returned empty vector."
        )
    return normalize(np.array(values, dtype="float32"))


def embed_batch(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 384), dtype="float32")
    payload = {
        "requests": [
            {
                "model": f"models/{EMBED_MODEL}",
                "content": {"parts": [{"text": t}]},
                "outputDimensionality": 384,
            }
            for t in texts
        ]
    }
    resp = requests.post(BATCH_EMBED_ENDPOINT, json=payload, timeout=30)
    if not resp.ok:
        raise RuntimeError(f"Gemini Batch Embedding error: {resp.text}")
    items = resp.json().get("embeddings", [])
    vecs = [normalize(np.array(item["values"], dtype="float32")) for item in items]
    return np.vstack(vecs).astype("float32")


def load_tag_embeddings() -> dict[str, np.ndarray]:
    if os.path.exists(TAG_EMB_CACHE):
        with np.load(TAG_EMB_CACHE) as loaded:
            if all(cat in loaded for cat in CATEGORIES):
                return {cat: np.array(loaded[cat], dtype="float32") for cat in CATEGORIES}

    emb_dict = {cat: embed_batch(tags.get(cat, [])) for cat in CATEGORIES}
    np.savez(TAG_EMB_CACHE, **emb_dict)
    return emb_dict


tag_embeddings = load_tag_embeddings()


def _extract_json_object(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    return json.loads(cleaned)


def analyze_sentiment_gemini(feedback: str) -> tuple[str, float]:
    prompt = (
        "Classify the sentiment of this doctor/clinic feedback as POSITIVE, NEGATIVE, or NEUTRAL, "
        "and provide a confidence score between 0.0 and 1.0. "
        'Reply strictly in JSON format like {"label": "POSITIVE", "score": 0.95}.\n\n'
        f"Feedback: {feedback}"
    )
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    resp = requests.post(GEN_ENDPOINT, json=payload, timeout=30)
    if not resp.ok:
        raise HTTPException(
            status_code=502, detail=f"Gemini API error: {resp.text}"
        )

    try:
        raw = (
            resp.json()
            .get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
        )
        parsed = _extract_json_object(raw)
        label = str(parsed.get("label", "NEUTRAL")).upper().strip()
        score = float(parsed.get("score", 0.5))
    except (ValueError, TypeError, KeyError, IndexError):
        return "NEUTRAL", 0.5

    if label not in {"POSITIVE", "NEGATIVE", "NEUTRAL"}:
        label = "NEUTRAL"
    score = max(0.0, min(1.0, score))
    return label, score


class FeedbackRequest(BaseModel):
    feedback: str = Field(..., min_length=1, description="Feedback text must not be empty")


def best_matching_tag(query_vec: np.ndarray, category: str) -> str:
    cat_tags = tags.get(category, [])
    cat_vecs = tag_embeddings.get(category)
    if not cat_tags or cat_vecs is None or cat_vecs.size == 0:
        return "general feedback"
    scores = cat_vecs @ query_vec
    best_idx = int(np.argmax(scores))
    return cat_tags[best_idx]


def classify_feedback(feedback: str) -> tuple[str, str]:
    cleaned_feedback = feedback.strip()
    if not cleaned_feedback:
        raise HTTPException(
            status_code=400, detail="Feedback cannot be empty or just spaces"
        )

    feedback_vec = get_embedding(cleaned_feedback)

    if NEUTRAL_KEYWORDS_PATTERN.search(cleaned_feedback):
        return "neutral", best_matching_tag(feedback_vec, "neutral")

    neutral_vecs = tag_embeddings.get("neutral")
    if neutral_vecs is not None and neutral_vecs.size > 0:
        neutral_scores = neutral_vecs @ feedback_vec
        if float(np.max(neutral_scores)) > 0.7:
            best_idx = int(np.argmax(neutral_scores))
            return "neutral", tags["neutral"][best_idx]

    label, score = analyze_sentiment_gemini(cleaned_feedback)
    if label == "POSITIVE" and score >= 0.65:
        category = "positive"
    elif label == "NEGATIVE" and score >= 0.65:
        category = "negative"
    else:
        category = "neutral"

    return category, best_matching_tag(feedback_vec, category)


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/classify/")
async def classify(request: FeedbackRequest):
    sentiment, tag = classify_feedback(request.feedback)
    return {"sentiment": sentiment, "tag": tag}


@app.api_route("/", methods=["GET", "HEAD"])
async def home():
    return {"message": "Doctor Feedback Sentiment Analysis API is running!"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
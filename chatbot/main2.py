import os
import faiss
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from sentence_transformers import SentenceTransformer

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# L2 distance threshold: lower values require closer semantic match.
SIMILARITY_THRESHOLD = 1.0

FAQ_SOURCE_FILE = "improved_faq-1.csv"
FAISS_INDEX_FILE = "faq_index.faiss"
FAQ_DATA_FILE = "faq_data.csv"


def load_or_build_index():
    if os.path.exists(FAISS_INDEX_FILE) and os.path.exists(FAQ_DATA_FILE):
        idx = faiss.read_index(FAISS_INDEX_FILE)
        data = pd.read_csv(FAQ_DATA_FILE)
        return idx, data

    data = pd.read_csv(FAQ_SOURCE_FILE)
    data.columns = ["question", "answer"]

    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embedder.encode(data["question"].tolist(), convert_to_numpy=True)
    dim = embeddings.shape[1]

    idx = faiss.IndexFlatL2(dim)
    idx.add(embeddings)

    faiss.write_index(idx, FAISS_INDEX_FILE)
    data.to_csv(FAQ_DATA_FILE, index=False)
    return idx, data


model = SentenceTransformer("all-MiniLM-L6-v2")
index, df = load_or_build_index()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable is not set.")

MODEL_NAME = "gemini-3.5-flash-lite"
GEMINI_ENDPOINT = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"{MODEL_NAME}:generateContent?key={GEMINI_API_KEY}"
)


def generate_prompt_template(user_query, word_limit):
    return (
        f"You are an AI assistant knowledgeable in various topics. "
        f"The user has asked: '{user_query}'. "
        f"Please provide a clear, concise, and informative answer in about {word_limit} words "
        f"that fully addresses the query. If further clarification is needed, indicate so."
    )


def format_response_template(generated_text):
    return (
        f"Here is the information you requested:\n\n{generated_text}\n\n"
        "If you have any additional questions, please let me know!"
    )


def get_gemini_response(user_query, word_limit=100):
    prompt = generate_prompt_template(user_query, word_limit)
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    headers = {"Content-Type": "application/json"}
    try:
        response = requests.post(
            GEMINI_ENDPOINT, json=payload, headers=headers, timeout=30
        )
        response.raise_for_status()
    except requests.exceptions.RequestException as exc:
        detail = exc.response.text if getattr(exc, "response", None) is not None else str(exc)
        print(f"[Gemini API Error] {detail}")
        return (
            "I'm sorry, but I'm having trouble generating a response right now. Please try again later."
        )

    result = response.json()
    generated_text = (
        result.get("candidates", [{}])[0]
        .get("content", {})
        .get("parts", [{}])[0]
        .get("text", "")
    )
    if not generated_text:
        print(f"[Gemini Empty Response] {result}")
        return (
            "I'm sorry, but I'm having trouble generating a response right now. Please try again later."
        )

    return format_response_template(generated_text)


def is_medical_query(query: str) -> bool:
    medical_keywords = [
        "medicine", "health", "doctor", "medical", "treatment", "diagnosis", "symptom",
        "illness", "disease", "cure", "infection", "surgery", "medication", "therapy",
        "emergency", "clinic", "hospital", "cataract", "cancer", "diabetes", "ulcer",
        "heart", "cardiac", "kidney", "renal", "liver", "stomach", "headache", "migraine",
        "fever", "flu", "asthma", "allergy", "hypertension", "arthritis", "anxiety",
        "depression", "stroke", "pneumonia", "bronchitis", "covid", "covid-19", "chronic",
        "acute", "obesity", "pain", "leg pain", "dengue", "malaria", "chickenpox",
        "chicken pox", "measles", "mumps", "arm pain", "back pain", "chest pain",
        "toothache", "earache", "sore throat", "dizziness", "nausea", "vomiting",
        "diarrhea", "constipation", "rash", "itching", "swelling", "inflammation",
        "fracture", "injury", "trauma", "seizure", "convulsion", "insomnia", "sleep",
        "appetite", "thyroid", "hormone", "sugar", "insulin", "wound", "burn", "sprain",
        "heartburn", "acid reflux", "indigestion", "bloating", "shortness of breath",
        "palpitations", "cough", "ear infection", "vision", "hearing", "otitis",
        "eczema", "psoriasis", "lupus", "autoimmune", "mental health", "tuberculosis",
        "strep throat", "sinusitis", "pertussis", "whooping cough", "hiv", "aids",
        "hepatitis a", "hepatitis b", "hepatitis c", "zika", "lyme disease", "giardiasis",
        "salmonellosis", "babesiosis", "shingles", "conjunctivitis", "cold sore", "acne",
        "dermatitis", "otitis media", "tonsillitis", "oral thrush", "osteoporosis", "gout",
        "bursitis", "hemorrhoids", "alzheimer's disease", "parkinson's disease", "dementia",
        "epilepsy", "osteopenia", "anemia", "sickle cell anemia", "hemophilia",
        "schizophrenia", "bipolar disorder", "coronary artery disease",
        "myocardial infarction", "heart failure", "arrhythmia", "cardiomyopathy",
        "endocarditis", "myocarditis", "aortic aneurysm", "copd", "emphysema",
        "chronic bronchitis", "pulmonary fibrosis", "bronchiectasis", "pleurisy",
        "lung cancer", "gerd", "peptic ulcer", "crohn's disease", "ulcerative colitis",
        "hepatitis", "cirrhosis", "pancreatitis", "gallstones", "celiac disease",
        "diverticulitis", "multiple sclerosis", "guillain–barré syndrome",
        "peripheral neuropathy", "meningitis", "encephalitis", "osteoarthritis",
        "rheumatoid arthritis", "muscular dystrophy", "hypothyroidism",
        "hyperthyroidism", "cushing's syndrome", "addison's disease", "acromegaly",
        "urinary tract infection", "nephrolithiasis", "acute kidney injury",
        "chronic kidney disease", "glomerulonephritis", "polycystic kidney disease",
        "endometriosis", "uterine fibroids", "ovarian cyst",
        "pelvic inflammatory disease", "prostate cancer", "erectile dysfunction",
        "basal cell carcinoma", "cellulitis", "systemic lupus erythematosus",
        "lymphoma", "leukemia", "anaphylaxis", "iron-deficiency anemia",
        "pernicious anemia", "thrombocytopenia", "multiple myeloma", "glaucoma",
        "age-related macular degeneration", "tinnitus", "hearing loss", "rubella",
        "norovirus", "rsv", "down syndrome", "cystic fibrosis", "marfan syndrome",
        "spina bifida", "breast cancer", "colorectal cancer", "melanoma", "proteinuria",
        "hematuria", "dysuria", "polyuria", "oliguria", "nocturia",
        "urinary retention", "urinary incontinence", "interstitial cystitis", "cystitis",
        "prostatitis", "bladder cancer", "urinary", "uremia", "creatinine", "bun",
        "glomerular filtration rate", "urine", "urinary problem", "urinary tract",
        "fatigue", "exhaustion", "muscle ache", "body ache", "night sweats", "chills",
        "shivering", "cold sweats", "runny nose", "stuffy nose", "nasal congestion",
        "sneezing", "sniffling", "coughing", "wheezing", "queasy", "nauseous",
        "pressure", "tightness", "squeezing", "lightheadedness", "feeling faint",
        "pins and needles", "stiff neck", "yawning", "food cravings", "blurred vision",
        "loss of smell", "loss of taste", "frequent urination", "thirsty",
        "weight loss", "weight gain", "cuts heal slowly", "difficulty breathing",
        "can't catch my breath", "air hunger", "labored breathing",
        "shallow breathing", "rapid breathing", "heavy breathing", "gasping for air",
        "panting", "feeling suffocated", "like i'm drowning", "chest feels tight",
        "chest feels heavy", "hyperventilating", "noisy breathing", "short breathe",
        "impotence", "premature ejaculation", "delayed ejaculation",
        "retrograde ejaculation", "piles", "cold", "common cold", "heart attack",
        "broken bone", "bruise", "nosebleed", "food poisoning", "stomach bug",
        "gastroenteritis", "dehydration", "hangover", "sleep apnea", "vertigo",
        "numbness", "high blood pressure", "low blood pressure", "hypotension",
        "irritable bowel syndrome", "ibs", "appendicitis", "hernia", "kidney stones",
        "gas", "flatulence", "belching", "bloody stool", "cavity", "tooth decay",
        "gingivitis", "gum disease", "pink eye", "sinus infection", "staph infection",
        "yeast infection", "sunburn", "hives", "blister", "itchy eyes",
        "eczema flare-up", "panic attack", "phobia", "ocd", "ptsd", "autism", "adhd",
        "restless leg syndrome", "narcolepsy", "binge eating disorder",
        "thyroid disorder", "hashimoto’s", "graves’ disease", "pcos",
        "gestational diabetes", "metabolic syndrome", "vitamin d deficiency",
        "pregnancy", "morning sickness", "miscarriage", "menstrual cramps", "pms",
        "amenorrhea", "dysmenorrhea", "menopause", "fibromyalgia", "bph",
        "prostate enlargement", "kidney infection", "pyelonephritis", "mono",
        "mononucleosis", "cholera", "typhoid fever", "tuberculosis (tb)", "rotavirus",
        "hepatitis d", "hepatitis e", "scleroderma", "sjogren’s syndrome",
        "psoriatic arthritis", "skin cancer", "squamous cell carcinoma",
        "breast tumor", "lung tumor", "prostate tumor", "pancreatic cancer",
        "leukemia subtype", "lymphoma subtype", "hodgkin’s lymphoma",
        "non-hodgkin’s lymphoma", "autism spectrum disorder", "addiction",
        "withdrawal", "electrolyte imbalance", "muscle strain", "sciatica",
        "plantar fasciitis", "infection", "bad", "viral infection",
        "bacterial infection", "fungal infection", "parasitic infection",
        "blood infection", "sepsis", "septicemia", "mrsa", "c. diff", "ringworm",
        "athlete's foot", "jock itch", "impetigo", "eye infection", "uti",
        "thrush", "black hairy tongue", "canker sore", "leukoplakia",
        "lichen planus", "geographic tongue", "oral cancer", "stomatitis",
        "glossitis", "mouth ulcer", "halitosis", "cervical radiculopathy",
        "whiplash", "goiter", "thyroid nodule", "lymph node swelling", "neck lump",
        "torticollis", "wrist pain", "finger pain", "hand numbness",
        "tingling in hands", "carpal tunnel syndrome", "trigger finger",
        "tendonitis", "hand arthritis", "ganglion cyst", "raynaud's phenomenon",
        "hand tremor", "knee pain", "ankle sprain", "calf cramp", "varicose veins",
        "shin splints", "deep vein thrombosis", "leg swelling", "leg fracture",
        "foot pain", "heel pain", "abdominal pain", "heart pain", "lung pain",
        "liver pain", "spleen pain", "pancreas pain", "kidney pain", "renal colic",
        "bladder pain", "head", "skull", "scalp", "face", "forehead", "temple",
        "eye", "eyelid", "eyelash", "eyebrow", "iris", "pupil", "lens", "retina",
        "ear", "earlobe", "ear canal", "nose", "nostril", "bridge of nose",
        "nasal cavity", "sinus", "mouth", "lip", "gum", "tooth", "tongue", "teeth",
        "jaw", "chin", "cheek", "throat", "palate", "uvula", "tonsil", "neck",
        "nape", "cervical spine", "shoulder", "clavicle", "collarbone", "arm",
        "upper arm", "elbow", "forearm", "wrist", "hand", "palm", "back of hand",
        "finger", "thumb", "index finger", "middle finger", "ring finger",
        "little finger", "knuckle", "nail", "chest", "breast", "areola", "nipple",
        "sternum", "rib", "spine", "torso", "abdomen", "navel", "waist", "back",
        "lower back", "lumbar", "hip", "pelvis", "buttock", "gluteus", "groin",
        "genital", "thigh", "hamstring", "kneecap", "patella", "leg", "calf",
        "shin", "ankle", "heel", "foot", "arch", "sole", "instep", "toe",
        "big toe", "second toe", "third toe", "fourth toe", "little toe",
        "achilles tendon", "brain", "spinal cord", "lung", "liver", "kidney",
        "pancreas", "spleen", "intestine", "small intestine", "large intestine",
        "colon", "rectum", "esophagus", "trachea", "larynx", "diaphragm",
        "bladder", "uterus", "ovary", "fallopian tube", "prostate", "testis",
        "penis", "scrotum", "urethra", "vagina", "vulva",
    ]
    query_lower = query.lower()
    return any(keyword in query_lower for keyword in medical_keywords)


def is_conversational_query(query: str) -> bool:
    conv_keywords = [
        "hey", "good morning", "good afternoon", "good evening", "thanks", "thank you"
    ]
    q = query.lower().strip()
    return any(q == kw or q.startswith(kw) or kw in q for kw in conv_keywords)


def get_faq_response(user_query, word_limit=100):
    if user_query.lower().strip() == "exit":
        return "Thank you for using the FAQ Bot. Have a great day!"

    if is_conversational_query(user_query):
        return get_gemini_response(user_query, word_limit)

    query_embedding = model.encode([user_query], convert_to_numpy=True)
    distances, _ = index.search(query_embedding, 1)

    if distances[0][0] > SIMILARITY_THRESHOLD:
        if is_medical_query(user_query):
            return get_gemini_response(user_query, word_limit)
        return (
            "Hmm, I couldn’t find a clear answer to your question. "
            "Could you please try rephrasing it? "
            "If you have any medical problem, book an appointment, or check our website for more details!"
        )

    matched_idx = int(_[0][0])
    return df.iloc[matched_idx]["answer"]


@app.get("/faq/")
def faq_query(
    query: str,
    word_limit: int = Query(
        100,
        description="The answer will be provided in approximately this many words (for Gemini responses)",
    ),
):
    response = get_faq_response(query, word_limit)
    return {"question": query, "answer": response}


@app.get("/")
def read_root():
    return {"Hello": "World"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
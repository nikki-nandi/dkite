import pickle
import numpy as np
import spacy
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------
# App setup
# -----------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------
# Load spaCy (lightweight)
# -----------------------
nlp = spacy.load("en_core_web_sm")

def preprocess(text: str) -> str:
    doc = nlp(text.lower())
    return " ".join(
        token.lemma_ for token in doc
        if token.is_alpha and not token.is_stop
    )

# -----------------------
# Load trained chatbot data
# -----------------------
with open("dikite_chatbot_model.pkl", "rb") as f:
    data = pickle.load(f)

questions = data["questions"]
answers = data["answers"]
vectorizer = data["vectorizer"]
question_vectors = data["question_vectors"]

# -----------------------
# API schema
# -----------------------
class ChatRequest(BaseModel):
    message: str

# -----------------------
# Chat endpoint
# -----------------------
@app.post("/chat")
def chat(req: ChatRequest):
    user_text = preprocess(req.message)

    if not user_text.strip():
        return {"reply": "Please ask a valid question."}

    user_vector = vectorizer.transform([user_text])
    similarities = cosine_similarity(user_vector, question_vectors)[0]

    best_index = int(np.argmax(similarities))
    best_score = similarities[best_index]

    if best_score < 0.3:
        return {"reply": "Sorry, I don't understand that question."}

    return {"reply": answers[best_index]}

# -----------------------
# Health check
# -----------------------
@app.get("/health")
def health():
    return {"status": "ok"}

import logging

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.explain import explain_prediction

log = logging.getLogger("classifier")
app = FastAPI(title="Text Classifier API")

bundle = joblib.load("models/classifier.joblib")
model, labels = bundle["model"], bundle["labels"]
tfidf, clf = model.named_steps["tfidf"], model.named_steps["clf"]
vocab = tfidf.get_feature_names_out()


class Request(BaseModel):
    text: str = Field(min_length=3, max_length=10000)
    explain: bool = False


class Response(BaseModel):
    label: str
    confidence: float
    top_terms: list[str] | None = None
    explanation: str | None = None
    explanation_source: str | None = None
    explanation_error: str | None = None


def top_terms_for(text, class_idx, k=5):
    """Words in the text that contributed most to the predicted class (tf-idf x coefficient)."""
    contrib = tfidf.transform([text]).multiply(clf.coef_[class_idx]).tocoo()
    pairs = sorted(zip(contrib.col, contrib.data), key=lambda p: p[1], reverse=True)[:k]
    return [str(vocab[c]) for c, v in pairs if v > 0]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Response)
def predict(req: Request):
    probs = model.predict_proba([req.text])[0]
    idx = int(probs.argmax())
    out = Response(label=labels[idx], confidence=round(float(probs[idx]), 3))
    if req.explain:
        out.top_terms = top_terms_for(req.text, idx)
        try:
            out.explanation, out.explanation_source = explain_prediction(req.text, out.label, out.confidence, out.top_terms)
        except Exception:
            log.exception("explanation failed")
            out.explanation_error = "explanation unavailable"
    return out

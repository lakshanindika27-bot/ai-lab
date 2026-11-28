import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Text Classifier API")
bundle = joblib.load("models/classifier.joblib")
model, labels = bundle["model"], bundle["labels"]


class Request(BaseModel):
    text: str = Field(min_length=3)


class Response(BaseModel):
    label: str
    confidence: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Response)
def predict(req: Request):
    probs = model.predict_proba([req.text])[0]
    idx = int(probs.argmax())
    return Response(label=labels[idx], confidence=round(float(probs[idx]), 3))

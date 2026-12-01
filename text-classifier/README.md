# Text Classifier API

Classifies text into 4 topics (space, hockey, graphics, politics) using TF-IDF + logistic regression,
served with FastAPI, tested with pytest and packaged with Docker.

Data: 20 Newsgroups (`sci.space`, `rec.sport.hockey`, `comp.graphics`, `talk.politics.misc`), with headers,
footers and quoted replies removed. Evaluated on the standard test split (1492 documents).

## Results

| Class | Precision | Recall | F1 |
|---|---|---|---|
| comp.graphics | 0.92 | 0.90 | 0.91 |
| rec.sport.hockey | 0.97 | 0.92 | 0.94 |
| sci.space | 0.78 | 0.89 | 0.84 |
| talk.politics.misc | 0.89 | 0.81 | 0.85 |
| **Accuracy / macro F1** | | | **0.89 / 0.89** |

## Run locally
```bash
pip install -r requirements.txt
python train.py                      # trains and writes models/classifier.joblib
uvicorn app.main:app --reload        # http://127.0.0.1:8000/docs
pytest -q
```

## Run with Docker
```bash
docker build -t text-classifier .
docker run -p 8000:8000 text-classifier
```
Add `-e ANTHROPIC_API_KEY` to enable the Claude backend for explanations (see below). Reaching an Ollama server
on the host from inside the container needs `OLLAMA_URL`; that path is untested.

## Example
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"text": "NASA launched a new rocket to orbit the moon"}'
```
Returns `{"label": "sci.space", "confidence": 0.954}`.

## Limitations
- Only 4 topics, a classical TF-IDF baseline; not tuned beyond default settings.
- Trained and tested on the same newsgroup style of text; it will not generalise to other kinds of text.

## Explanations (optional)
`POST /predict` with `"explain": true` also returns the words that pushed the model toward its label
(TF-IDF x coefficient) and a short plain-language explanation written by an LLM from those words.

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"text": "NASA launched a new rocket to orbit the moon", "explain": true}'
```

```json
{"label": "sci.space", "confidence": 0.954,
 "top_terms": ["moon", "nasa", "orbit", "rocket", "launched"],
 "explanation": "The text mentions NASA, moon, and rocket, which pushed the model to predict ...",
 "explanation_source": "ollama:qwen2.5:3b", "explanation_error": null}
```

**Backends** (`EXPLAIN_BACKEND=auto|claude|ollama`): with `ANTHROPIC_API_KEY` set it uses Claude (and falls back to
Ollama if the call fails); without a key it uses a local Ollama model, so the text never leaves the machine.
`OLLAMA_MODEL` picks the model (default: the first non-embedding model installed), `OLLAMA_URL` the server.

**Measured on an 8 GB, CPU-only laptop (WSL2):** `qwen2.5:3b` takes about 37 s per request once loaded, and about 3 minutes
for the first request after the model was unloaded. `qwen2.5:7b` did not answer within 10 minutes on the same machine.
Explanations from the small local model are simple; the Claude backend was not benchmarked here.

- Grounded: the LLM only sees the text, the label, the confidence and the classifier's top words.
- Degrades gracefully: if no backend answers, the prediction is still returned with `explanation_error` set.
- Tests mock the LLM backends (fake Ollama server), so the test suite needs no key, model or network.
- `explain` is off by default because of the latency above.

## Demo
[Watch the 3-minute demo video](PASTE_YOUTUBE_LINK_HERE)

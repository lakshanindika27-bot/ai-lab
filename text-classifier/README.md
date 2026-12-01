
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

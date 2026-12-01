# ai-lab: a measured, local RAG pipeline

[![CI](https://github.com/lakshanindika27-bot/ai-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/lakshanindika27-bot/ai-lab/actions)
[![Security: 100% Local](https://img.shields.io/badge/Security-100%25%20Local-green)](SECURITY.md)
[![Private Data](https://img.shields.io/badge/Data-Private-blue)](SECURITY.md)
[![Dependabot](https://img.shields.io/badge/Dependabot-Enabled-success)](https://github.com/lakshanindika27-bot/ai-lab/network/dependencies)

A small RAG system built and evaluated locally (Ollama: `llama3.2:3b`, `nomic-embed-text`; ChromaDB). The goal was not a demo but a measured system: every design choice below was tested against an eval set.

**Headline results** (default config: 0.95 distance threshold + lexical grounded check, local `llama3.2:3b` + `nomic-embed-text`, ChromaDB):
- **Tuning sets:** 9/10 easy and 3/4 hard questions answered with correct citations, and every out-of-scope question correctly refused (11/11).
- **Held-out set (10-document corpus):** 10/10 answered, 9/9 correctly refused. This is optimistic: the questions were drafted after seeing tuning results and the set is small (see *Held-out caveats*).
- **Caching:** latency cut by about 86% (168.8s to 24.4s) and prompt tokens by about 76% on repeated questions.

## Repository layout

The numbered folders are the experiments in the order they were built; each step reuses code from the earlier ones.

| Path | Purpose |
|---|---|
| `01-rag/` | Baseline: sentence-window chunking, embeddings, and storage in ChromaDB (`ingest.py`), then plain retrieval + answer (`ask.py`) |
| `02-structured/` | Structured (validated JSON) answers, distance threshold, grounded check, retry/abstain (`ask_structured.py` is the core module) |
| `03-evals/` | Eval sets, eval runners, and saved `results_*.txt` |
| `04-agents/` | Tool-calling agent experiment |
| `05-cost-cache/` | Token metering and answer caching |
| `06-serve/` | FastAPI server (`server.py`) |
| `scripts/` | Dataset validation and ChromaDB helper scripts |
| `tests/` | pytest suite (run in CI) |
| `data/` | Source documents used for the knowledge base |

The scripts add the earlier step folders to `sys.path` rather than being installed as a package, so run them from the repository root.

## Pipeline
1. `01-rag/ingest.py`: sentence-window chunking (2 sentences, stride 1) -> embeddings -> ChromaDB
2. `02-structured/ask_structured.py`: retrieve -> distance threshold -> LLM returns validated JSON (`answer`, `answerable`, `citations`, `evidence`) -> checks -> retry or abstain
3. `03-evals/`: easy set (15 questions), hard set (10 questions; paraphrases and near-miss questions whose topic is in the docs but whose answer is not)
4. `04-agents/`: tool-calling agent experiment over the same pipeline (compared with the fixed pipeline)
5. `05-cost-cache/`: token and latency metering, retries with backoff, answer cache
6. `06-serve/`: FastAPI server and Docker image; CI builds and boots the image

## Results (threshold 0.95)

| Configuration | Hard: answered | Hard: abstained | Easy: answered | Easy: abstained | Hard-set time |
|---|---|---|---|---|---|
| Evidence quote check only | 4/4 | 3/6 | 10/10 | 5/5 | 249s |
| + 3b LLM verifier | 1/4 | 6/6 | 6/10 | 5/5 | 361s |
| + 7b LLM verifier | 4/4 | 6/6 | 6/10 | 5/5 | 1410s |
| + lexical grounded check (default) | 3/4 | 6/6 | 9/10 | 5/5 | 198s |

## Findings
- **Retrieval was not the main problem.** 13 of 14 answerable questions had the right source at rank 1. But distance alone cannot separate answerable questions from near-misses: near-miss questions had closest-chunk distances of 0.57-0.65, while some answerable ones sat at 0.87-0.92. A single threshold only removes clearly off-topic questions cheaply (no LLM call).
- **The 3b model answers from its own knowledge** (parametric leakage): it returned correct-looking commands for questions the documents do not cover, and quoted an unrelated but real sentence as "evidence". A check that the quote exists in the context did not catch this.
- **LLM verifiers were noisy.** The 3b verifier rejected correct answers and accepted an irrelevant quote. The 7b verifier fixed the hard set but still rejected 4 of 10 easy questions and was about 7x slower than the lexical check.
- **A cheap lexical check worked best here:** require most answer tokens to appear in the quoted evidence. It matched the 7b verifier on abstention at roughly the cost of no verifier.

## Limitations
- Only 25 questions, written by me; design choices and thresholds were tuned on the same questions (no held-out set), so the numbers are optimistic.
- The grounded check is lexical: a correct paraphrased answer can be rejected (1 miss on each set).
- Tiny corpus (5 short documents); retrieval behavior on larger corpora is untested.

## Run

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    ollama pull llama3.2:3b && ollama pull nomic-embed-text
    python 01-rag/ingest.py
    python 02-structured/ask_structured.py "How do I start a FastAPI server?"
    python 03-evals/run_evals.py --max-distance 0.95
    python 03-evals/run_evals.py --eval-file 03-evals/eval_set_hard.json --max-distance 0.95

## Agent experiment (04-agents)

A tool-calling agent (llama3.2:3b) with `search_docs` and `list_sources` tools, evaluated on the same 25 questions. Answerable = "searched and did not abstain" (looser than the pipeline metric, which also checks the citation); abstention is detected by string match.

| Configuration | Answerable answered | Abstention | Abstained without searching | Avg steps | Time |
|---|---|---|---|---|---|
| Baseline | 7/14 | 5/11 | n/a | 1.7 | 554s |
| Distance gate in tool | 8/14 | 6/11 | n/a | 1.7 | 535s |
| Gate + forced search | 10/14 | 3/11 | n/a | 2.3 | 685s |
| Tool = full RAG pipeline | 3/14 | 8/11 | 5 | 1.6 | 627s |
| Tool = pipeline + forced search | 7/14 | 5/11 | 2 | 2.4 | 978s |
| (reference) pipeline without agent | 12/14 | 11/11 | n/a | n/a | about 300s |

### Agent findings
- For this 3b model the fixed pipeline beat every agent configuration on recall, abstention and time. The agent's value is multi-step questions (for example comparing git and docker), which this eval set barely covers.
- The agent often skipped the search tool and answered or abstained directly. Forcing a search raised recall but lowered abstention in both tool variants.
- A high abstention score can be misleading: with the pipeline tool, 5 of the 8 correct abstentions happened without any search, and the same behaviour shows up as missed answerable questions.
- Without the gate, the agent answered near-miss questions from its own knowledge (for example pip uninstall) even after searching.

### Agent limitations
- Only the 3b model was tested; a larger model may behave differently.
- Pipeline and agent numbers use different metrics and are not strictly comparable.
- Abstention detection is a string match; the guardrails in the pipeline tool were tuned on these same questions.

## Cost and caching (05-cost-cache)

Ollama runs locally, so tokens and seconds stand in for cost. `meter.py` wraps the Ollama calls (token counts, latency, retries with exponential backoff, timeout); `cached_ask.py` caches answerable results keyed by the normalized question plus model, thresholds and a hash of the data files (editing a document invalidates the cache). Benchmark on the first 10 easy-set questions:

| Pass | Time | Chat calls | Embed calls | Prompt tokens | Output tokens | Cache hits |
|---|---|---|---|---|---|---|
| Cold (empty cache) | 168.8s | 12 | 10 | 2694 | 649 | 0/10 |
| Warm (same questions) | 24.4s | 3 | 1 | 645 | 177 | 9/10 |
| Case/punctuation changes | 23.3s | 3 | 1 | 645 | 177 | 9/10 |

### Caching findings
- A cache hit costs no LLM call, no embedding call and no tokens. Warm passes cut chat calls from 12 to 3.
- The remaining warm cost is one question that ends in abstention after 3 attempts (inferred from the call counts). Abstentions are not cached, so that triple cost repeats on every request. Caching abstentions that follow retry exhaustion would remove it, but this was not tested.
- Normalization (lowercase, punctuation stripped) makes trivial variants hit. The cache is exact-match, so real paraphrases are expected to miss (not tested).

### Caching limitations
- Only 10 questions; timings are noisy and the cold pass includes model load.
- Hosted-API prompt caching was not tested (local models only).

### Retry check
Pointing the client at an unreachable port fails after 3.0 seconds with a ConnectionError, consistent with 3 attempts and exponential backoff (1s, then 2s). Timeouts on a hung server were not tested.

## Serving (06-serve)

A FastAPI app (`06-serve/server.py`) exposes `GET /health` and `POST /ask` (validated input, structured JSON reply with `answerable`, `citations`, `evidence`, `cached`, `seconds`; HTTP 503 on backend errors). It is packaged as a Docker image (`Dockerfile`, installing `requirements.txt`). The container reaches Ollama on the host with `--network host` (Docker Engine inside WSL Ubuntu); documents and the vector store are mounted as volumes, so the image contains no data.

Smoke test, local server and container:

| Request | Result |
|---|---|
| `GET /health` | status ok, model and threshold reported |
| Question answered from the docs (container) | `answerable: true`, `cached: false`, 68.6s (first request, likely includes model load) |
| Same question again | `cached: true`, 0.0s |
| Off-topic question (local server) | `answerable: false` in 0.2s (distance gate, no LLM call) |
| Question shorter than 3 characters | HTTP 422 validation error |

### Serving limitations
- A known miss reproduces through the API: "How do I start a FastAPI server?" abstains (the lexical check rejects the answer) and costs 138s then 32s per request, because retries run and abstentions are not cached. There is no per-request time budget.
- The cache lives inside the container and is lost when it stops; one worker, a synchronous endpoint, no authentication, no rate limiting.
- Only a smoke test was run (no load test). CI (GitHub Actions) builds the image, boots the container and checks `/health` and input validation (HTTP 422), but it has no Ollama, so answers and evals are not tested in CI.

Run it:

    docker build -t ai-lab-rag .
    docker run -d --rm --network host -v "$PWD/data:/app/data" -v "$PWD/chroma_db:/app/chroma_db" ai-lab-rag
    curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' -d '{"question":"How do I create a Python virtual environment?"}'

(Run `python 01-rag/ingest.py` first so `chroma_db` exists.)

## Held-out check (10-document corpus)

The corpus was extended from 5 to 10 documents (SQL, HTTP, bash scripting, pytest, networking) and 19 new questions were written (10 answerable, 9 unanswerable: 5 near-misses on the new topics, 4 off-topic). The default configuration was run once with no changes afterwards (threshold 0.95, lexical grounded check, no LLM verifier).

| Metric | Result |
|---|---|
| Answerable answered | 10/10 |
| Correct citation | 10/10 |
| Correct abstention | 9/9 (5 near-misses, 4 off-topic) |
| Total time | 538.8s (slowest, an abstention: 192.3s) |

### Held-out caveats
- The questions were drafted by an AI assistant that had already seen the earlier tuning results, so this is not a blind test.
- 19 questions only: a perfect score bounds the failure rate rather than proving it is zero (rule of three: up to about 16% at 95% confidence).
- Many answerable questions echo the wording of their document, which is easier than the tuning set (this set scored higher than the tuning set, which suggests easier questions rather than a better system). Only 5 near-miss questions.
- The earlier tables in this README were measured on the original 5-document corpus; see the sensitivity check below for the 10-document corpus.
- The near-miss abstentions were slow (20s to 192s), consistent with retries before giving up.

### Sensitivity to corpus size
The 25 tuning questions were re-run after the corpus grew from 5 to 10 documents (same configuration). Accuracy was unchanged on both sets; run time was higher but is noisy, so no cause is claimed. This is not a held-out result (the questions were used for tuning), and 10 short documents is still a small corpus.

| Set | 5 documents | 10 documents |
|---|---|---|
| Easy: answered / citation / abstention | 9/10, 9/10, 5/5 | 9/10, 9/10, 5/5 |
| Hard: answered / citation / abstention | 3/4, 3/4, 6/6 | 3/4, 3/4, 6/6 |

## Other projects in this repo

| Project | What it shows |
|---|---|
| [`text-classifier/`](text-classifier/) | TF-IDF + logistic regression (accuracy 0.89), served with FastAPI, tested with pytest, packaged with Docker |
| [`self-driving/`](self-driving/) | OpenCV lane detection with temporal smoothing; both lanes shown in 98% of frames, line jitter cut from 18 px to 3 px |
| [`rl-driving/`](rl-driving/) | DQN agent on highway-env vs a random baseline; crash rate 96% to 70% after 30k steps (single seed) |

## Demo
[Watch the 3-minute demo video](PASTE_YOUTUBE_LINK_HERE)

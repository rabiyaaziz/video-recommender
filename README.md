# Video Recommender

A hybrid video recommendation API that combines **hand-written "watch next" links** with **semantic similarity from sentence embeddings**, evaluated against a hand-labelled answer key.

**Live demo:** https://video-recommender-1096199199799.northamerica-northeast2.run.app
(opens the interactive API docs; see `GET /videos` for every ID and title, then try `watched = v1,v4`. The first request after idle can take ~30 s while the server loads the model; after that, ~0.1 s)

## Why I built this

I kept noticing how YouTube recommends videos I didn't expect, yet they're exactly what I want to watch next, and how the ads I see always seem to know what I'll want to buy. I wanted to know how that actually works, so I built my own recommender and measured every decision instead of guessing. The most interesting discovery: neither signal works alone. Hand-written links know what comes *next*, embeddings know what's *similar*, and combining them beat links alone by over 50%.

## Results

| What | Result |
|---|---|
| Recommendation quality (precision@3, 18 hand-labelled queries) | **0.35 → 0.54** (+54%) by combining links + embeddings vs links alone |
| Top pick correct (precision@1) | **78%** hybrid vs 50% links-only |
| Ranking speed (top 10 of 6,136 candidates) | **2.90 ms → 0.37 ms** (87% faster) with bucket sort vs full sort |
| Repeated requests | **1.8× faster** with an LRU cache (50 warm runs) |
| Docker rebuild after a code change | **110.1 s → 0.5 s** by installing dependencies before copying code |
| Tests | **31** (logic, embeddings, ranking, metrics, API, cache eviction, redirect, LLM prompt and failure path) |

Every choice behind these numbers is written down with its options and trade-offs in **[DECISIONS.md](DECISIONS.md)**.

## How it works

```
GET /recommend?watched=v1,v4&k=3
        │
        ▼
 FastAPI (validates input, LRU cache)
        │
        ▼
 weighted hybrid score for every unwatched video:
   0.5 × links    (how many watched videos link to it, scaled 0–1)
 + 0.5 × meaning  (average cosine similarity of all-MiniLM-L6-v2 embeddings)
        │
        ▼
 {
   "recommendations": ["v5", "v2", "v9"],
   "unknown_ids": [],
   "titles": {"v1": "Intro to Python", "v4": "Python Dicts",
              "v5": "Hash Maps Explained", "v2": "Python Lists", "v9": "Python Sets"}
 }
```

`titles` lets a person judge the picks without looking up IDs: *Intro to Python + Python Dicts → Hash Maps Explained*.

Some videos have **no links at all** (for example `v22`, Building a REST API), so link-only ranking can never recommend them. The embeddings find them by meaning. That's the cold-start problem this project addresses.

## "Why this video?" (local LLM)

With [Ollama](https://ollama.com) running locally, `?explain=true` adds a one-sentence explanation for the top pick, written by Llama 3.2 3B and grounded in the recommender's real scores (link count and topic similarity):

```bash
ollama pull llama3.2:3b
EXPLAIN_ENABLED=1 uvicorn recommender.api:app --reload
```

Example for `watched = v1,v4`:

```json
"explanation": {
  "video": "v5",
  "text": "This is a good next video because it builds upon the concepts introduced in the \"Intro to Python\" video, providing a more in-depth exploration of Python dictionaries, which are a fundamental data structure in Python."
}
```

It's local-only: the live demo returns `"explanation": null`, because running an LLM in the public app would either add gigabytes to the image or expose a paid API to anyone with the link (see DECISIONS #25).

## Run it

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn recommender.api:app --reload
```

Then open **http://localhost:8000/docs** to try the API in your browser. (The first start downloads the ~90 MB embedding model.)

```bash
python -m pytest        # run the tests
python evaluate.py      # precision@k for every method, k = 1..5, weight sweep, per-row results
python benchmark.py     # ranking strategies + cache benchmark
```

### With Docker

```bash
docker build -t video-recommender .
docker run -p 8080:8080 video-recommender
```

Then open **http://localhost:8080/docs**.

### Deployment

Deployed on **Google Cloud Run** (Toronto region) from the same Dockerfile:

```bash
gcloud run deploy video-recommender --source . --region northamerica-northeast2 --allow-unauthenticated --memory 2Gi --max-instances 2
```

## Evaluation

The answer key (`data/eval_set.json`) was written by hand from video titles and descriptions only, **without** looking at the `related` links. Otherwise link-only ranking would just be grading itself.

| Method | precision@3 | % of best possible |
|---|---|---|
| links only | 0.35 | 49% |
| embeddings only | 0.33 | 46% |
| **hybrid (weighted 0.5)** | **0.54** | **74%** |

- **Neither signal alone is enough.** Embeddings find videos on the *same topic*; links capture the *next step* in a learning path (Big-O → Binary Search). Links-only also runs out of videos: it recommends nothing at all after Lo-fi Beats.
- **Robust:** the hybrid wins at every k from 1 to 5, and every weight from 0.4 to 0.9 scores the same, so 0.5 isn't a lucky pick.
- **Sanity check:** the deliberately unrelated video (a pasta recipe) is never recommended by any method.
- **Limitation:** 18 queries labelled by one person, so exact numbers are directional.

## Project structure

```
recommender/
  loader.py      catalog → link graph
  recommend.py   counting + 3 ranking strategies (sort, heap, bucket)
  embeddings.py  text → vectors, similarity, meaning scores
  hybrid.py      tiered and weighted hybrid rankers
  metrics.py     precision@k
  explain.py     grounded LLM prompt + Ollama client
  api.py         FastAPI endpoints (/recommend, /videos), validation, LRU cache
data/            30-video catalog + hand-labelled eval set (see data/README.md)
tests/           31 pytest tests
evaluate.py      quality experiment
benchmark.py     speed experiment
DECISIONS.md     every design decision with options and trade-offs
```

## At YouTube scale

| Here | At scale |
|---|---|
| 30 videos in a JSON file | A database, queried only for what's needed |
| Vectors computed at startup | Computed on upload, stored in a vector database with approximate nearest-neighbour search |
| Hand-written links | Links learned from viewing data ("people who watched X next watched Y") |
| In-memory LRU cache | A shared cache (e.g. Redis) across many servers |
| Hand-labelled evaluation | A/B tests on real engagement |
| Local LLM explanations | A hosted model behind authentication and rate limits |
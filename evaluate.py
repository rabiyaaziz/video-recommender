"""Compare recommendation methods with precision@k on a hand-labelled answer key.

HOW IT WORKS
  data/eval_set.json is the answer key: each row is a watch history ("watched")
  and the videos a real viewer would want next ("relevant"), written by hand
  WITHOUT looking at the "related" lists, so graph-only can't grade itself.

  Each method gets only "watched" and returns a ranked list.
  precision@k = (how many of its top k are in "relevant") / k

EXAMPLE (one row, K = 3)
  watched   = ["v4"]                 (Python Dicts)
  relevant  = ["v5", "v2", "v1"]
  method returns ["v5", "v6", "v2"]
                   ✓     ✗     ✓    → 2 hits → precision@3 = 2/3 = 0.67

BEST POSSIBLE SCORE
  A row can't score more hits than it has right answers.
  {"watched": ["v3"], "relevant": ["v8"]} has 1 right answer,
  so even a perfect method gets at most 1 hit out of 3 slots.

  Current set: max hits per row = 3, 1, 2, 1, 2, 2, 2, 2 = 15
               total slots      = 8 rows × 3 = 24
               best possible    = 15 / 24 = 0.625

RESULTS (Nov 30, 8 videos, 8 rows)
  graph-only       0.46  (11/24 hits, 73% of best)
  embeddings-only  0.54  (13/24 hits, 87% of best)
  tiered/weighted  0.58  (14/24 hits, 93% of best)
  → combining links + meaning: 0.46 → 0.58 (+26%) over graph-only
  → hybrids tie: the set is too small to separate them (next: bigger catalog)
"""
import json

from sentence_transformers import SentenceTransformer

from recommender.loader import load_graph
from recommender.recommend import recommend, rank_sort
from recommender.embeddings import load_texts, embed_all, meaning_scores
from recommender.hybrid import rank_tiered, rank_weighted
from recommender.metrics import precision_at_k

K = 3

# 1. Load everything once
graph = load_graph("data/videos.json")
model = SentenceTransformer("all-MiniLM-L6-v2")
vectors_by_id = embed_all(load_texts("data/videos.json"), model)
with open("data/eval_set.json") as f:
    eval_set = json.load(f)

# 2. The methods to compare: each takes a watch history, returns a ranked list
methods = {
    "graph-only":      lambda w: recommend(w, graph, K),
    "embeddings-only": lambda w: rank_sort(meaning_scores(w, vectors_by_id), K),
    "tiered":          lambda w: rank_tiered(w, graph, vectors_by_id, K),
    "weighted 0.3":    lambda w: rank_weighted(w, graph, vectors_by_id, 0.3, K),
    "weighted 0.5":    lambda w: rank_weighted(w, graph, vectors_by_id, 0.5, K),
    "weighted 0.7":    lambda w: rank_weighted(w, graph, vectors_by_id, 0.7, K),
}

# 3. Best possible score (a row can't score more hits than it has right answers)
max_hits = 0
for row in eval_set:
    max_hits += min(K, len(row["relevant"]))
best_possible = max_hits / (K * len(eval_set))

# 4. Score each method on every row, then average
print(f"precision@{K} over {len(eval_set)} watch histories")
print(f"best possible: {best_possible:.3f}\n")
for name, method in methods.items():
    scores = []
    for row in eval_set:
        recommended = method(row["watched"])
        scores.append(precision_at_k(recommended, row["relevant"], K))
    average = sum(scores) / len(scores)
    print(f"{name:16} {average:.2f}   ({average / best_possible:.0%} of best possible)")
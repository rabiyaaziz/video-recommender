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
  {"watched": ["v21"], "relevant": ["v22"]} has 1 right answer,
  so even a perfect method gets at most 1 hit out of 3 slots.
  Current set: 39 max hits / (18 rows × 3 slots = 54) = 0.722

RESULTS (Nov 30, 30 videos, 18 rows)
  graph-only       0.35  (49% of best)
  embeddings-only  0.33  (46% of best)
  tiered           0.54  (74% of best)
  weighted 0.3     0.52  (72% of best)
  weighted 0.5/0.7 0.54  (74% of best)
  → combining links + meaning: 0.35 → 0.54 (+54%) over graph-only
  → neither signal alone is enough: embeddings = "same topic", links = "next step"
  (earlier run, 8 videos / 8 rows, best possible 0.625:
   graph 0.46 (73%), embeddings 0.54 (87%), hybrids 0.58 (93%))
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


# 2. One function that runs any method by name
def run_method(method, watched, weight=None, k=K):
    if method == "graph-only":
        return recommend(watched, graph, k)
    if method == "embeddings-only":
        return rank_sort(meaning_scores(watched, vectors_by_id), k)
    if method == "tiered":
        return rank_tiered(watched, graph, vectors_by_id, k)
    if method == "weighted":
        return rank_weighted(watched, graph, vectors_by_id, weight, k)


# Each entry: (label to print, method name, weight)
methods = [
    ("graph-only", "graph-only", None),
    ("embeddings-only", "embeddings-only", None),
    ("tiered", "tiered", None),
]
# Weight sweep: 0.0 = meaning only, 1.0 = links only
for weight in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    methods.append((f"weighted {weight}", "weighted", weight))

# 3. Best possible score (a row can't score more hits than it has right answers)
max_hits = 0
for row in eval_set:
    max_hits += min(K, len(row["relevant"]))
best_possible = max_hits / (K * len(eval_set))

# 4. Score each method on every row, then average
print(f"precision@{K} over {len(eval_set)} watch histories")
print(f"best possible: {best_possible:.3f}\n")
for label, method, weight in methods:
    scores = []
    for row in eval_set:
        recommended = run_method(method, row["watched"], weight)
        scores.append(precision_at_k(recommended, row["relevant"], K))
    average = sum(scores) / len(scores)
    print(f"{label:16} {average:.2f}   ({average / best_possible:.0%} of best possible)")


# 5. Does the result hold at other k? (compact table)
compare = [
    ("graph-only", "graph-only", None),
    ("embeddings-only", "embeddings-only", None),
    ("tiered", "tiered", None),
    ("weighted 0.5", "weighted", 0.5),
]
k_values = [1, 2, 3, 4, 5]

print("\nprecision@k for k = 1..5")
print(f"{'':16}" + "".join(f"  k={k}  " for k in k_values))

best_text = f"{'best possible':16}"
for k in k_values:
    hits = 0
    for row in eval_set:
        hits += min(k, len(row["relevant"]))
    best_text += f"  {hits / (k * len(eval_set)):.2f} "
print(best_text)

for label, method, weight in compare:
    row_text = f"{label:16}"
    for k in k_values:
        scores = []
        for row in eval_set:
            recommended = run_method(method, row["watched"], weight, k)
            scores.append(precision_at_k(recommended, row["relevant"], k))
        row_text += f"  {sum(scores) / len(scores):.2f} "
    print(row_text)


# 6. Inspect: what does each method actually recommend? Does the outlier (v30, Pasta) ever appear?
print(f"\nTop {K} per watch history")
for row in eval_set:
    print(f"\nwatched {row['watched']}   right answers {row['relevant']}")
    for label, method, weight in compare:
        recommended = run_method(method, row["watched"], weight)
        marks = []
        for video_id in recommended:
            if video_id in row["relevant"]:
                marks.append(video_id + " ✓")
            elif video_id == "v30":
                marks.append(video_id + " ⚠ PASTA")
            else:
                marks.append(video_id)
        print(f"  {label:16} {marks}")
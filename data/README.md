# Data

## videos.json: the catalog (30 videos)
Each video: `id`, `title`, `description`, `category`, `related` (hand-written "watch next" links).

Design choices:
- **`related` links are deliberately incomplete**, like real hand-curated data. For example, Python Sets (v9) isn't linked to Hash Maps (v5), even though they're closely related. That's where embeddings should help.
- **Three cold-start videos have no links:** v22 (REST API), v25 (Word Embeddings), v30 (Pasta). Graph-only can never recommend them.
- **v1–v8 are the original catalog and are unchanged**, so the original tests still hold.
- **v30 (Pasta) is a deliberate outlier:** no good recommender should suggest it to a coding viewer.
- Topics: coding (Python + algorithms), web, ml, music, study, cooking.

## eval_set.json: the answer key for evaluate.py
Each row: `watched` (a watch history) and `relevant` (what a viewer would really want next).
Written by hand from titles/descriptions only, **without looking at `related`**, so graph-only can't grade itself.
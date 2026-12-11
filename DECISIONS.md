# Decision Log

## 1. Graph storage: hashmap (dict of lists)
- **Options:** list of lists, adjacency matrix, database
- **Chose:** dict `{video_id: [related_ids]}`
- **Why:** O(1) lookup by id vs O(n) scanning a list. Trade-off: slightly more memory for much faster lookups.

## 2. Data format: JSON file
- **Why:** keeps data separate from code, human-readable, built into Python.
- **Trade-off:** fine for a small catalog. In production I'd use a database for scale,
  safe concurrent updates, access control, and querying only what's needed.
  Only the loaders (`load_graph`, `load_texts`) would change.

## 3. JSON shape: list of video records
- **Why:** each video is a record with several fields (id, title, description, category, related);
  a list of records is the standard JSON shape. Each loader converts it into the
  dict its part of the recommender needs, keeping only what's used.

## 4. Testing: pytest
- **Options:** pytest, unittest (built-in), manual print checks
- **Chose:** pytest
- **Why:** one command finds and runs every test automatically (files and
  functions named `test_*`), and shows exactly which assert failed and why.
  Plain `assert` keeps tests short and readable, vs. unittest's class boilerplate.
- **Regression safety net:** the tests re-run in one command after every change. On Day 3, the refactor (splitting counting from ranking) kept all 5 tests passing, which proved nothing broke. API tests (TestClient) do the same for the endpoint, with no server needed.
- **Trade-off:** one extra dependency to install, but it's the industry standard.

## 5. Ranking: count with a dict, then sort
- **Decision:** Count how many watched videos point to each related video, then sort by count (highest first).
- **Options:** A set for deduping plus separate counting, or a dict alone.
- **Why:** Dict keys are unique, so one dict both dedupes and counts. My first version used `seen.add()` to dedupe; once I added counting, that became redundant, so I removed it. `seen` now holds only watched videos.
- **Sorting:** `.sort()` sorts in place; `sorted()` would create a copy I don't need.
- **Trade-off:** Sorting every candidate is O(m log m), even if I only need the top k. A heap could do O(m log k). I compared them on Day 3: see #9.

## 6. Unknown video IDs
- **Decision:** Skip watched IDs that aren't in the graph (`if watch in graph`).
- **Options:** Crash with a KeyError, skip silently, or reject with an error.
- **Why:** On Day 4, `watched` comes from a URL anyone can type. One bad ID shouldn't crash recommendations for everyone.
- **Trade-off:** Skipping hides bad input. **Superseded by #12** (skip + report + log).

## 7. Separate counting from ranking
- **Decision:** Split `recommend()` into `count_related()` (builds counts) and `rank_*()` (orders them). `recommend()` just calls both.
- **Why:** Lets me swap ranking strategies without touching counting, and lets the benchmark time only the ranking step so the comparison is fair.
- **`k` parameter:** `k=None` returns all results (Python slices treat `None` as "to the end"), so existing callers didn't break. The API will pass a real k.
- **Trade-off:** Two extra function calls; negligible.

## 8. Tie-breaking
- **Decision:** When counts are equal, the smaller video ID (string order) comes first.
- **Why:** Results must be deterministic (same input → same output). Otherwise a bug a user reports can't be reproduced, so it can't be debugged, and switching ranking strategies would silently change what users see.
- **Per strategy:** sort uses `(-count, id)`; bucket sorts each bucket only when it's read (worst case O(m log m) if every video ties); heap uses `heapq.nsmallest` with the same key, because strings can't be negated for a hand-written min-heap. I wrote the heap manually first (see git history), then switched once the tie rule needed a custom key.
- **Options:** No rule (arbitrary order), smaller ID first, by title.
- **Trade-off:** Slightly more complex ranking code in each strategy.

## 9. Default ranking strategy: bucket sort
- **Decision:** `recommend()` uses `rank_bucket`.
- **Why it matters:** Counting is O(E). Sorting is O(m log m), and when most links point to different videos (m ≈ E), ranking is the bottleneck.
- **Benchmark** (`benchmark.py`: 10,000 videos, 50 related each, 200 watched → m = 6,136; averaged over 50 runs):

  | Strategy | k = 10 | k = None |
  |---|---|---|
  | sort | 2.90 ms | 2.67 ms |
  | heap | 0.53 ms | 2.95 ms |
  | bucket | 0.37 ms | 1.30 ms |

- **Why bucket:** Counts are small integers (max = number of watched videos), so there are few buckets. At small k it only sorts the top few buckets. It was fastest in both cases.
- **Heap:** about 5× faster than sort at small k (O(m log k)), but slowest at k = None, where `nsmallest` falls back to a full sort plus a key call per item.
- **Trade-off:** Bucket's worst case (every video ties) is still O(m log m) because of the tie rule, no worse than sort. Big-O alone would not have predicted these constants, which is why I measured.

## 10. Web framework: FastAPI + Uvicorn
- **Decision:** Serve recommendations through FastAPI, run by Uvicorn.
- **Options:** Flask, Django, FastAPI.
- **Why:** FastAPI validates inputs from type hints and auto-generates interactive docs (`/docs`); Flask needs both added by hand, and Django is a full web framework, far more than one endpoint needs. FastAPI doesn't listen for requests itself, so it needs an ASGI server: Uvicorn is the standard one.
- **Trade-off:** One more dependency (a server) than a script, and FastAPI is newer than Flask.

## 11. Validate input at the API edge
- **Decision:** `watched` is required and `k` must be ≥ 1 (`Query(ge=1)`); invalid requests get a 422 with a clear message.
- **Why:** I found a bug by sending `k=-1`: `rank_bucket` returned everything while `rank_sort` dropped the last item, so the two strategies disagreed. Invalid input is now rejected where it enters, so the internal functions can trust their inputs.
- **Whitespace:** each ID is stripped after splitting. Bug found: `watched=v1, v4` turned into `" v4"`, which was reported as unknown *and* v4 got recommended even though it was already watched. Only outer spaces are stripped; an ID like `"v 4"` is left as-is so it shows up in `unknown_ids`. I first used `.index()` to replace each item, but that rescans the list every time (O(n²)), so I switched to an index loop (O(n)).
- **Trade-off:** Validation lives in the API, so other callers of `recommend()` must pass a valid `k` themselves.

## 12. Unknown video IDs: skip, report and log
- **Decision:** Unknown IDs are skipped, returned in `unknown_ids`, and logged as a warning.
- **Options:** Skip silently, reject the whole request (400), or skip and report.
- **Why:** One deleted video shouldn't block all recommendations (rules out 400), but silently skipping hides the problem. The calling app's developer sees `unknown_ids`; I see the warning in the server logs.
- **Trade-off:** A slightly bigger response.

## 13. Load the catalog once at startup
- **Decision:** `load_graph()` runs once when the server starts, not on every request.
- **Why:** Re-reading the JSON file on every request wastes disk I/O for identical data.
- **Trade-off:** Catalog changes need a server restart.

## 14. Embeddings: pretrained all-MiniLM-L6-v2
- **Decision:** Turn each video's text into a 384-number vector with a small pretrained sentence model.
- **Options:** Hand-labelled scores, word counting (TF-IDF), a bigger model (all-mpnet-base-v2), a paid API.
- **Why:** Hand labels don't scale. Word counting scores 0 when two titles share no words ("Python Dicts" vs "Hash Maps Explained"). MiniLM is small (~90 MB), fast on a laptop, free and offline (no API key, no per-request cost), which should also keep the planned Cloud Run deploy cheap.
- **Trade-off:** Less accurate than bigger models. The precision@k evaluation will show whether that matters.

## 15. Embed title + description, not title alone
- **Decision:** Added a `description` to every video and embed `"title. description"`.
- **Evidence** (`explore_embeddings.py`):

  | Text embedded | vs Hash Maps | vs Lo-fi |
  |---|---|---|
  | "Python Dicts" | 0.078 | 0.077 |
  | "Python Dictionaries" | 0.119 | 0.068 |
  | + descriptions | 0.463 | 0.114 |

- **Reference:** the same description reworded scored 0.916, so ~0.9 means "same text", ~0.4–0.5 "same topic", ~0.1 "unrelated".
- **Why:** 2–3 word titles carry too little meaning, and slang ("Dicts") isn't understood. With descriptions, same-topic videos clearly separate from unrelated ones.
- **Trade-off:** Every video now needs a good description; clickbait text would mislead the model.

## 16. Encode once, compare with cosine per request
- **Decision:** `embed_all` encodes every video once; `similar()` only runs cosine similarity against the stored vectors, skipping the video itself, and reuses `rank_sort` (highest score first, ID as final tie-break).
- **Why:** Encoding runs the model (slow); cosine is cheap math. Cosine compares direction (the mix of meaning), not size; the model's vectors are normalized, so it ranks the same as distance.
- **Testing:** Tests use hand-made 2-number vectors, so they're fast and have known correct answers without loading the model.
- **At scale:** New uploads would be encoded on upload and stored in a vector database; here, vectors are built at startup.

## 17. Meaning score: average similarity to the watch history
- **Decision:** A candidate's meaning score is the average cosine similarity to each watched video (unknown IDs skipped).
- **Options:** Average, or highest (max) similarity.
- **Why:** Average rewards fitting the whole history and is stable; max lets one random video dominate. Trade-off: average dilutes mixed interests (a Python video scores lower for a Python + music viewer).
- **Code:** a running `total` per candidate, so `scores` only ever holds finished averages.

## 18. Two hybrid rankers: tiered and weighted
- **Tiered:** sort by `(-count, -meaning, id)`. Links always win; meaning only breaks count ties.
- **Weighted:** `score = weight × (count / known watched) + (1 − weight) × meaning`. Count is scaled to 0–1 first, otherwise raw counts (0, 1, 2…) would drown out meaning (0–1) and the weight would be meaningless.
- **Weight sweep (0.0–1.0):** 0.0 scores 0.33 (matches embeddings-only) and 1.0 scores 0.35 (matches graph-only), confirming the formula. Every weight from 0.4 to 0.9 scores 0.54, a flat plateau, so 0.5 is a robust default in the middle of it, not a lucky pick.
- **Implementation note:** the sweep first used lambdas in a loop, which risks Python's late-binding bug (every lambda would read the last weight). Replaced them with a plain `run_method()` function and (label, method, weight) tuples.
- **Not built:** meaning-first tiered. Meaning scores are decimals that almost never tie, so count would never be checked; it would act like embeddings-only, which is already evaluated.
- **Candidates:** the union of linked and embedded videos, so a video missing from either signal isn't silently dropped.
- **Tests:** the same tiny data gives opposite orders (tiered → `["linked", "similar"]`, weighted 0.3 → `["similar", "linked"]`).

## 19. Evaluation: precision@3 on a hand-labelled answer key
- **Decision:** `data/eval_set.json` holds 18 watch histories with the videos a viewer would really want next, written from titles/descriptions only, before running any method.
- **Options:** `related` lists as the answer key (rejected: graph-only would grade itself), same category = relevant (rejected: with few categories every method scores ~100%, so it can't separate them), hand-labelled (chosen).
- **Metric:** precision@k divides by k, so returning fewer than k results isn't rewarded. Best possible is 0.722 (39 max hits / 54 slots), because some rows have fewer than 3 right answers.
- **Results** (`evaluate.py`, 30 videos, 18 queries):

  | Method | precision@3 | % of best possible |
  |---|---|---|
  | graph-only | 0.35 | 49% |
  | embeddings-only | 0.33 | 46% |
  | tiered | 0.54 | 74% |
  | weighted 0.3 | 0.52 | 72% |
  | weighted 0.5 / 0.7 | 0.54 | 74% |

- **Takeaway:** neither signal works alone; combined, precision@3 rose from 0.35 to 0.54 (+54% relative, +19 points) over graph-only. Embeddings find "same topic", while links capture "next step in a learning path" (Recursion → DP), so they complement each other. Their scores can't simply be added, because both find the same easy hits.
- **Robustness across k:** the hybrid beats both single signals at every k from 1 to 5, staying at 70–78% of the best possible. Compared as % of best, because raw scores shrink as k grows.

  | k | best possible | graph-only | embeddings-only | hybrid |
  |---|---|---|---|---|
  | 1 | 1.00 | 0.50 | 0.44 | **0.78** |
  | 3 | 0.72 | 0.35 | 0.33 | **0.54** |
  | 5 | 0.47 | 0.21 | 0.30 | **0.36** |

- **Top pick:** at k = 1 the hybrid's first recommendation is right 78% of the time vs 50% for graph-only. At k = 4–5 embeddings overtake graph-only, because graph-only runs out of linked videos.
- **Why k = 3 is the headline:** most labelled queries have 1–3 right answers; larger k mostly counts empty slots.
- **Confidence:** with 18 queries, one row moves precision@1 by about 6 points, so exact numbers are directional. The hybrid winning at every k is the reliable part.
- **Earlier run** (8 videos, 8 queries, best possible 0.625): graph 0.46 (73%), embeddings 0.54 (87%), hybrids 0.58 (93%). Too small and too easy to separate methods, which is why the catalog and eval set were grown.
- **Limitation:** 18 queries labelled by one person. Hybrid differences of 0.02 are about one hit, so tiered vs. weighted is still undecided. Next: more queries and a second labeller.
- **Per-row inspection** (`evaluate.py` step 6): the outlier v30 (Pasta) is never recommended by any method. Graph-only often returns fewer than 3 videos (none for Lo-fi), embeddings-only picks same-topic videos instead of next steps (Big-O → more algorithms instead of Binary Search; Intro ML misses Linear Regression), and the hybrid combines both. Some "misses" are reasonable picks absent from the answer key (Classical Piano → Study With Me), which shows the cost of a single labeller.

## 20. Catalog: 30 videos with deliberately incomplete links
- **Decision:** Grew the catalog from 8 to 30 videos across 6 topics (see `data/README.md`).
- **Why:** 8 videos had too few "wrong" options, so every method looked decent. Links are left incomplete on purpose, like real hand-curated data, and 3 videos have no links (cold start), so the evaluation can show where embeddings help.
- **Bug found:** a test used `v10` as a fake unknown ID; once v10 became a real video, the test failed. Fixed with `v999`. Lesson: test IDs shouldn't be able to collide with real data.

## 21. The API serves weighted 0.5
- **Decision:** `/recommend` now uses `rank_weighted` (weight 0.5) instead of graph-only.
- **Why:** The evaluation showed graph-only is the weakest live option (precision@3 0.35 vs 0.54). Tiered and weighted tied; weighted was chosen because it can rank a strongly related unlinked video above a weakly linked one, and 0.5 sits in the middle of the weight sweep's plateau.
- **Weight not exposed in the URL:** it's a tuning decision backed by evaluation, not something callers should change.
- **Startup cost:** the API now loads the embedding model and encodes the catalog once at startup (slower start, fast requests).
- **Not loaded:** `eval_set.json`; the answer key is only for `evaluate.py`.
- **Trade-off:** catalog changes need a server restart (same as #13). At scale, new uploads would be encoded on upload and stored in a vector database instead.

## 22. Cache recommendations in memory
- **Decision:** `api.py` keeps an LRU cache (`OrderedDict`, created once at startup) keyed by `(sorted watched IDs, k)`; a hit skips `rank_weighted`.
- **Key design:** IDs are sorted after stripping, so `v1,v4` and `v4,v1` share one entry; `k` is included because different k means a different answer; tuples are used because lists can't be dict keys.
- **Key cost:** sorting the watched IDs is O(w log w), where w is the number of watched videos (usually a handful), so it's negligible next to ranking, which computes cosine similarity for every candidate against every watched video (about O(n × w × 384)).
- **What's cached:** only the recommendations. Unknown-ID checks and warning logs still run on every request, so repeated bad IDs keep showing up in the logs.
- **Placement:** in the API layer, not inside `rank_weighted`, so evaluation and tests always measure the real ranking logic.
- **Benchmark** (`benchmark.py`, 50 warm runs each): miss 2.47 ms, hit 1.37 ms (1.8× faster). A first single-request test showed 11×, but that included one-time warm-up costs; averaging after a warm-up removed them. With 30 videos, most of a request is framework overhead; the saving grows with catalog size.
- **Bounded with LRU:** the cache is an `OrderedDict` capped at 1,000 entries. A hit moves the entry to the end (`move_to_end`); when a miss pushes it over the limit, the least recently used entry is removed (`popitem(last=False)`). Both are O(1). A plain queue wouldn't work, since it evicts by insertion order even if an entry was just used. A test proves eviction with a limit of 2 (via `monkeypatch`), clearing the cache first because earlier API tests already fill it. At scale: a shared cache like Redis, so multiple servers share hits.
- **Memory:** OrderedDict uses a bit more memory per entry (it keeps links for ordering), but the 1,000-entry cap makes total memory bounded, which a plain dict can't guarantee.
- **Why 1,000:** a safe placeholder (only a few MB). With real traffic, I'd measure hit rate at different sizes and pick the smallest cap where hits stop improving.

## 23. Package the API with Docker
- **Decision:** A `Dockerfile` builds an image with Python 3.15-slim, the dependencies, the embedding model and the code; `CMD` starts Uvicorn.
- **Why:** The same image runs identically on my laptop and in the cloud (Cloud Run runs container images), with no "works on my machine" setup.
- **Layer order:** `requirements.txt` is copied and installed before the code, so code-only changes reuse the slow pip install from cache (rebuilds take seconds).
- **Measured:** cold build 110.1s → rebuild after a code change 0.5s; the pip install and model download are reused from cache, and only the code layer is rebuilt.
- **CPU-only PyTorch:** installed from PyTorch's CPU index; the default Linux build includes GPU libraries this service doesn't need, making the image much larger.
- **Model baked in:** downloaded at build time, so containers start without fetching it from the internet.
- **Startup command:** `--host 0.0.0.0` so requests from outside the container reach it; the port comes from `$PORT` (default 8080), which Cloud Run sets. `exec` makes Uvicorn the main process so it receives stop signals directly and shuts down cleanly.
- **`.dockerignore`:** excludes `venv/` (built for macOS, not Linux), caches and `.git/`.

## 24. Deploy to Google Cloud Run
- **Decision:** Deployed the Docker image to Cloud Run (Toronto region) with `gcloud run deploy --source .`; live at https://video-recommender-1096199199799.northamerica-northeast2.run.app
- **Why Cloud Run:** runs a container without managing servers and scales to zero when idle, so a low-traffic demo costs about $0.
- **Build on Google's machines (`--source`):** my Mac is ARM; Cloud Run runs x86. Building in Cloud Build produces the right architecture automatically.
- **Settings:** `--memory 2Gi` (PyTorch + model), `--max-instances 2` (caps cost if a bot spams the link), `--allow-unauthenticated` (public demo).
- **Trade-off:** scale to zero means a cold start (~10–30 s) on the first request after idle, while the model loads.
- **Cost safety:** $5 monthly budget alert; image cleanup keeps only the 2 most recent versions.
- **Permission fix:** first deploy failed because the default build service account lacked permissions; granted it `roles/run.builder`.
- **Root redirect:** `/` returns a 307 to `/docs`, so the bare link opens the interactive docs instead of "Not Found". The test uses `follow_redirects=False` to check the redirect itself (307 + location `/docs`); following it would only see the final page and would still pass if the redirect were replaced by any page that returns 200. A test should check the behaviour I built, not just that something worked in the end.
- **Input hint:** `watched` has a description and example (`v21`) so visitors know the ID format.
- **Cold start measured:** 34.3 s for the first request after idle vs 0.14 s warm. Most of it is loading PyTorch and the embedding model at startup. `--cpu-boost` (extra CPU during startup) didn't noticeably help (still ~30 s). Planned fix: precompute the video vectors at build time so the server doesn't need PyTorch to start.

## 25. "Why this video?" explanations with a local LLM (Ollama)
- **Decision:** `GET /recommend?explain=true` adds a one-sentence explanation for the top pick, written by Llama 3.2 3B running locally through Ollama.
- **Grounded, not invented:** the prompt gives the model the recommender's real facts (how many watched videos link to the pick, the similarity score) and says to use only those facts. `similarity_label` turns the score into "low / moderate / high" in code, so the model doesn't misjudge 0.46 as "high".
- **Model choice (measured):** an early 1B run invented a different video title. At temperature 0 (no randomness), 1B gave the same answer every run but ignored the scores; 3B used them. 3B takes ~1.4 s per call once loaded.
- **Top pick only:** one call (~1.4 s) instead of three (~4 s).
- **Behind a flag:** only runs when `EXPLAIN_ENABLED=1`. Cloud Run has no Ollama, so the live app returns `"explanation": null` instead of trying.
- **Why local-only, not on Cloud Run:** running Ollama inside the container would add ~2 GB to the image, make the 34 s cold start much worse and need ~4 GB RAM; calling a hosted LLM (Gemini, Claude) would cost money per request and expose a paid API to anyone with the public link. For a demo, local-only costs $0 and the README shows real example output. If it needed to be live, I'd use a hosted model with authentication (only allowed users), per-user rate limits (no one can flood it) and a spending cap (calls stop once spending hits a set limit).
- **Never crashes:** if Ollama is down or slow, `ask_llm` logs a warning and returns `None`; recommendations still come back.
- **Testing:** only deterministic parts are tested automatically: the prompt (including a check that the score is rounded, since `"0.46" in "0.4632"` is also true), the similarity label boundaries, the failure path, and the API wiring with a fake LLM. Real LLM answers change, so they're checked by hand.
- **Readable results:** `/recommend` returns a `titles` map and `GET /videos` lists the catalog, so a visitor can judge whether "Intro to Python + Python Dicts → Hash Maps Explained" is a good pick instead of reading bare IDs. The explanation is labelled with the video it describes.
- **Tests check keys, not whole responses:** adding `titles` broke two tests that compared the entire response dict; they now assert each key they care about, so new fields don't cause false failures.
- **Limitation:** even 3B doesn't always mention both facts.

## 26. Precompute embeddings at build time (cold start)
- **Problem:** every cold start imported PyTorch, loaded the model and embedded all 30 videos: 34.3 s before the first response. The vectors are the same every time, so this was repeated work.
- **Fix:** `precompute.py` embeds the videos once during `docker build` and saves `data/vectors.json`. The API only reads that file, and cosine similarity is now plain Python (`math`) instead of `util.cos_sim`, so the API never imports PyTorch.
- **Checked:** 31 tests pass; evaluation unchanged (precision@3 0.35 → 0.54), so the new cosine gives the same results.
- **Measured:** cold start 34.3 s → 1.2–2.3 s over 4 cold requests (median ~1.5 s, ~20× faster; each after 15+ min idle, `curl -w time_total`). Warm requests ~0.3 s.
- **Trade-off:** changing `videos.json` now needs a rebuild (redeploy), not just a restart. Fine for 30 rarely-changing videos. At YouTube scale, an upload pipeline would embed each new video once and store it in a vector database; the serving app would query it and hold no vectors at all.
- **Not committed:** `data/vectors.json` is gitignored because it's generated from `videos.json`; every deploy rebuilds it, so the two can never disagree.
- **Not yet done:** PyTorch and the model are still inside the image (needed at build time). A multi-stage build could remove them for a smaller image.
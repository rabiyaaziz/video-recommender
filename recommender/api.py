import logging
import json
import os

from fastapi.responses import RedirectResponse
from fastapi import FastAPI, Query

from recommender.embeddings import load_vectors, embed_all, load_texts, meaning_scores
from recommender.hybrid import rank_weighted
from recommender.loader import load_graph
from recommender.explain import ask_llm, build_prompt

from collections import OrderedDict


logger = logging.getLogger(__name__)

app = FastAPI()
graph = load_graph("data/videos.json")

# Vectors are computed once by precompute.py (at Docker build time), so startup
# never loads PyTorch or the model: that was most of the 30 s cold start
vectors_by_id = load_vectors("data/vectors.json")

CACHE_SIZE = 1000
cache = OrderedDict()

# Off unless EXPLAIN_ENABLED=1: Cloud Run has no Ollama, so the live app never tries it
EXPLAIN_ENABLED = os.environ.get("EXPLAIN_ENABLED") == "1"

with open("data/videos.json") as f:
    titles = {video["id"]: video["title"] for video in json.load(f)}


def explain_top_pick(watched_list, recommendations):
    """Explain the top recommendation with the local LLM, or return None."""
    if not EXPLAIN_ENABLED or not recommendations:
        return None
    top = recommendations[0]
    known = [w for w in watched_list if w in graph]
    linked_count = sum(1 for w in known if top in graph[w])
    similarity = meaning_scores(watched_list, vectors_by_id).get(top, 0)
    prompt = build_prompt(
        [titles[w] for w in known], titles[top], linked_count, len(known), similarity
    )
    return {"video": top, "text": ask_llm(prompt)}


@app.get("/", include_in_schema=False)
def root():
    """Send visitors of the bare URL to the interactive docs."""
    return RedirectResponse(url="/docs")


@app.get("/videos")
def list_videos():
    """List every video's ID and title, so visitors know what to put in `watched`."""
    return [{"id": video_id, "title": title} for video_id, title in titles.items()]


@app.get("/recommend")
def get_recommendations(
    watched: str = Query(
        description="Comma-separated video IDs, e.g. v21 or v1,v4. See GET /videos for every ID and title",
        examples=["v21"],
    ),
    k: int | None = Query(default=None, ge=1),
    explain: bool = Query(default=False, description="Add an LLM explanation for the top pick (local only)"),
):    
    """Recommend videos for a watch history.

    Ranks candidates with a weighted hybrid (0.5): half from hand-written
    links, half from meaning (sentence-embedding similarity), so unlinked
    but related videos can still be recommended. Unknown IDs are skipped
    and returned in `unknown_ids`.
    """
    
    watched_list = watched.split(",")

    for i in range(len(watched_list)):
        watched_list[i] = watched_list[i].strip()

    unknown = []
    
    
    for video_id in watched_list:
        if video_id not in graph:
            unknown.append(video_id)

    if unknown:
        logger.warning("Unknown video ids: %s", unknown)

    watched_list.sort()
    key = (tuple(watched_list), k)      # sorted → any order hits the same entry; k included because k=1 and k=5 are different answers

    if key in cache:
        recommendations = cache[key]    # cache hit: skip the expensive ranking
        cache.move_to_end(key)          # hit: mark as most recently used
    else:
        recommendations = rank_weighted(watched_list, graph, vectors_by_id, k=k)
        cache[key] = recommendations    # save for next time
        if len(cache) > CACHE_SIZE:
            cache.popitem(last=False)   # over the limit: remove the least recently used

    shown = [v for v in watched_list if v in titles] + recommendations
    response = {
        "recommendations": recommendations,
        "unknown_ids": unknown,
        "titles": {v: titles[v] for v in shown},   # so a human can judge the picks
    }    
    if explain:
        response["explanation"] = explain_top_pick(watched_list, recommendations)
    return response
    

    
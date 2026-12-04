import logging

from fastapi.responses import RedirectResponse
from fastapi import FastAPI, Query
from sentence_transformers import SentenceTransformer

from recommender.embeddings import embed_all, load_texts
from recommender.hybrid import rank_weighted
from recommender.loader import load_graph

from collections import OrderedDict


logger = logging.getLogger(__name__)

app = FastAPI()
graph = load_graph("data/videos.json")
model = SentenceTransformer("all-MiniLM-L6-v2")
vectors_by_id = embed_all(load_texts("data/videos.json"), model)
CACHE_SIZE = 1000
cache=OrderedDict()

@app.get("/", include_in_schema=False)
def root():
    """Send visitors of the bare URL to the interactive docs."""
    return RedirectResponse(url="/docs")

@app.get("/recommend")
def get_recommendations(
    watched: str = Query(
        description="Comma-separated video IDs, e.g. v21 or v1,v4 (IDs run v1 to v30)",
        examples=["v21"],
    ),
    k: int | None = Query(default=None, ge=1),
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

    return {
        "recommendations": recommendations,
        "unknown_ids": unknown,
    }

    
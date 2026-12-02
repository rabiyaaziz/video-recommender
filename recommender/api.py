import logging

from fastapi import FastAPI, Query
from sentence_transformers import SentenceTransformer

from recommender.embeddings import embed_all, load_texts
from recommender.hybrid import rank_weighted
from recommender.loader import load_graph


logger = logging.getLogger(__name__)

app = FastAPI()
graph = load_graph("data/videos.json")
model = SentenceTransformer("all-MiniLM-L6-v2")
vectors_by_id = embed_all(load_texts("data/videos.json"), model)



@app.get("/recommend")
def get_recommendations(watched: str, k: int | None = Query(default=None, ge=1)):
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

    return {
        "recommendations": rank_weighted(watched_list, graph, vectors_by_id, k=k),
        "unknown_ids": unknown,
    }
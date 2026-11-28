import logging

from fastapi import FastAPI, Query

from recommender.loader import load_graph
from recommender.recommend import recommend

logger = logging.getLogger(__name__)

app = FastAPI()
graph = load_graph("data/videos.json")


@app.get("/recommend")
def get_recommendations(watched: str, k: int | None = Query(default=None, ge=1)):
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
        "recommendations": recommend(watched_list, graph, k),
        "unknown_ids": unknown,
    }
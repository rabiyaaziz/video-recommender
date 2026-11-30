#1. load_texts(path)          → {"v1": "Intro to Python. Beginner introduction...", ...}
#2. embed_all(texts, model)   → every video's vector, computed ONCE
#3. similar(video_id, k)      → the top k most similar videos

import json
from sentence_transformers import util
from recommender.recommend import rank_sort



def load_texts(path):
    """Return {video_id: "title. description"} from a JSON file."""

    with open(path) as f:
        videos = json.load(f)
    texts = {}
    for video in videos:
        texts[video["id"]] = ". ".join([video["title"], video["description"]])
    return texts


def embed_all(texts, model):
    """Return {video_id: vector} by encoding every text once with the model."""

    ids = list(texts.keys())
    strings = list(texts.values())
    vectors = model.encode(strings)

    vectors_by_id={}

    for index in range(len(ids)):
        vectors_by_id[ids[index]] = vectors[index]

    return vectors_by_id


def similar(video_id, vectors_by_id, k=None):
    """Return the k videos most similar in meaning to video_id."""
    
    if video_id not in vectors_by_id:
        return []
    
    video_vector = vectors_by_id[video_id]
    scores = {}
    for other_id, other_vector in vectors_by_id.items():
        if other_id != video_id:
            scores[other_id] = float(util.cos_sim(video_vector, other_vector))
    
    return rank_sort(scores, k)

def meaning_scores(watched, vectors_by_id):
    """Return {video_id: average similarity to the watched videos}, excluding watched ones."""
    scores = {}
    watched_set = set(watched)

    for candidate_id, candidate_vector in vectors_by_id.items():
        if candidate_id in watched_set:
            continue  # never recommend something already watched

        total = 0
        known_count = 0
        for watched_id in watched:
            if watched_id in vectors_by_id:  # skip unknown IDs like v99
                watched_vector = vectors_by_id[watched_id]
                total += float(util.cos_sim(candidate_vector, watched_vector))
                known_count += 1

        if known_count > 0:
            scores[candidate_id] = total / known_count  # average similarity

    return scores
        
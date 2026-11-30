from recommender.recommend import count_related
from recommender.embeddings import meaning_scores


def rank_tiered(watched, graph, vectors_by_id, k=None):
    """Rank candidates by link count first, then meaning, then ID."""
    counts = count_related(watched, graph)              # {video_id: number of links}
    meanings = meaning_scores(watched, vectors_by_id)   # {video_id: average similarity}

    # every video either signal knows about (a video can have links but no vector, or the reverse)
    candidates = set(counts) | set(meanings)

    sort_keys = []
    for video_id in candidates:
        count = counts.get(video_id, 0)        # 0 if nothing links to it
        meaning = meanings.get(video_id, 0)    # 0 if it has no vector
        sort_keys.append((-count, -meaning, video_id))   # negatives = highest first

    sort_keys.sort()
    ranked = [video_id for _, _, video_id in sort_keys]
    return ranked[:k]
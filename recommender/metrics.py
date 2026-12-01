def precision_at_k(recommended, relevant, k):
    """Return the fraction of the top k recommendations that are relevant.

    Example:
        recommended = ["v5", "v6", "v2", "v7"],  relevant = ["v5", "v2", "v1"],  k = 3
        top 3:      v5   v6   v2
        relevant?   ✓    ✗    ✓    → 2 hits
        precision@3 = 2 / 3 = 0.67
    """
    top_k = recommended[:k]          # only the first k count
    relevant_set = set(relevant)     # O(1) membership checks
    count = 0
    for video_id in top_k:
        if video_id in relevant_set:
            count += 1
    return count / k                 # divide by k: returning fewer than k isn't rewarded
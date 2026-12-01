from recommender.metrics import precision_at_k

def test_precision_only_counts_top_k():
    recommended = ["v5", "v6", "v2", "v1"]
    relevant = ["v5", "v2", "v1"]
    # top 3 = v5 ✓, v6 ✗, v2 ✓ → 2 hits; v1 is 4th, so it doesn't count
    assert precision_at_k(recommended, relevant, 3) == 2 / 3

def test_fewer_than_k_is_not_rewarded():
    # only 1 recommendation, and it's correct; empty slots count as misses
    # dividing by 1 would give a "perfect" 1.0, dividing by k gives 1/3
    assert precision_at_k(["v8"], ["v8"], 3) == 1 / 3

def test_no_recommendations_scores_zero():
    # e.g. graph-only for Lo-fi (v3): no related links → returns []
    assert precision_at_k([], ["v8"], 3) == 0
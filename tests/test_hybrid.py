from recommender.hybrid import rank_tiered

def test_tiered_count_then_meaning():
    graph = {"w": ["linked"]}                 # "w" links to "linked"
    vectors_by_id = {
        "w":        [1.0, 0.0],
        "linked":   [0.0, 1.0],   # linked, but unrelated in meaning
        "similar":  [1.0, 0.0],   # no link, but same meaning as w
    }
    assert rank_tiered(["w"], graph, vectors_by_id) == ["linked", "similar"]
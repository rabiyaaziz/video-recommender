from recommender.hybrid import rank_tiered, rank_weighted


def test_tiered_count_then_meaning():
    graph = {"w": ["linked"]}                 # "w" links to "linked"
    vectors_by_id = {
        "w":        [1.0, 0.0],
        "linked":   [0.0, 1.0],   # linked, but unrelated in meaning
        "similar":  [1.0, 0.0],   # no link, but same meaning as w
    }
    # linked:  count 1, meaning 0   → key (-1,  0.0, "linked")
    # similar: count 0, meaning 1   → key ( 0, -1.0, "similar")
    # tiered sorts by count first, so the link wins even though meaning is unrelated
    assert rank_tiered(["w"], graph, vectors_by_id) == ["linked", "similar"]
    assert rank_tiered(["w"], graph, vectors_by_id) == ["linked", "similar"]


def test_weighted_lets_meaning_win():
    graph = {"w": ["linked"]}
    vectors_by_id = {
        "w":       [1.0, 0.0],
        "linked":  [0.0, 1.0],
        "similar": [1.0, 0.0],
    }
    # known watched = 1, so scaled count = count / 1
    # linked:  0.3 × 1 + 0.7 × 0 = 0.3
    # similar: 0.3 × 0 + 0.7 × 1 = 0.7
    # same data as the tiered test, opposite order: weight lets meaning win
    assert rank_weighted(["w"], graph, vectors_by_id, weight=0.3) == ["similar", "linked"]

   
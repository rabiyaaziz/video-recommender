from recommender.embeddings import similar

def test_similar_ranks_by_meaning():
    vectors_by_id = {
        "ice_cream": [0.9, 0.0],
        "cake":      [0.8, 0.1],
        "wings":     [0.1, 0.9],
    }
    assert similar("ice_cream", vectors_by_id) == ["cake", "wings"]

def test_similar_unknown_id():
    vectors_by_id = {"cake": [0.8, 0.1]}
    assert similar("pizza", vectors_by_id) == []
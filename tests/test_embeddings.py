from recommender.embeddings import similar, meaning_scores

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

def test_meaning_scores_averages():
    vectors_by_id = {
        "a": [1.0, 0.0],
        "b": [0.0, 1.0],
        "c": [1.0, 0.0],   # same direction as a
    }
    # How cosine similarity works (what util.cos_sim does):
    #   1. multiply-and-add the matching numbers (dot product)
    #   2. find each arrow's LENGTH with the Pythagorean theorem: sqrt(x^2 + y^2)
    #   3. divide step 1 by the two lengths, so length cancels out
    #      and only DIRECTION is compared (same direction = same topic)
    #
    # c vs a:  (1*1 + 0*0) / (1 * 1) = 1   → same direction, related
    # c vs b:  (1*0 + 0*1) / (1 * 1) = 0   → right angle, unrelated
    #
    # meaning score for c = average = (1 + 0) / 2 = 0.5
    # a and b are the watched videos, so they are not scored
    assert meaning_scores(["a", "b"], vectors_by_id) == {"c": 0.5}
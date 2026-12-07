from fastapi.testclient import TestClient

from recommender.api import app

import recommender.api as api # import the module (not CACHE_SIZE) so monkeypatch changes the value the route reads

client = TestClient(app)


def test_recommend_ok():
    response = client.get("/recommend?watched=v1,v4&k=2")
    assert response.status_code == 200
    data = response.json()
    assert data["recommendations"] == ["v5", "v2"]
    assert data["unknown_ids"] == []


def test_missing_watched():
    response = client.get("/recommend")
    assert response.status_code == 422


def test_invalid_k():
    response = client.get("/recommend?watched=v1&k=0")
    assert response.status_code == 422


def test_unknown_id_reported():
    response = client.get("/recommend?watched=v1,v99")
    assert response.status_code == 200
    assert response.json()["unknown_ids"] == ["v99"]


def test_spaces_after_commas():
    response = client.get("/recommend?watched=v1, v4&k=2")
    data = response.json()
    assert data["recommendations"] == ["v5", "v2"]
    assert data["unknown_ids"] == []


def test_lru_evicts_least_recently_used(monkeypatch):
    monkeypatch.setattr(api, "CACHE_SIZE", 2)   # tiny limit for this test only; pytest restores 1000 afterwards
    api.cache.clear()                           # start empty so entries from earlier tests don't affect the result

    client.get("/recommend?watched=v1&k=3")     # A (miss) → [A]
    client.get("/recommend?watched=v2&k=3")     # B (miss) → [A, B]
    client.get("/recommend?watched=v1&k=3")     # A (hit)  → [B, A]
    client.get("/recommend?watched=v3&k=3")     # C (miss) → [B, A, C] → evict B → [A, C]

    # keys are (tuple of sorted IDs, k); ("v1",) needs the comma to be a one-item tuple
    assert list(api.cache.keys()) == [(("v1",), 3), (("v3",), 3)]


def test_root_redirects_to_docs():
    # follow_redirects=False: stop at the 307 so we can check the redirect itself,
    # instead of following it and only seeing the final /docs page
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/docs"


def test_explain_is_off_by_default():
    response = client.get("/recommend?watched=v1&k=3&explain=true")
    assert response.json()["explanation"] is None    # flag not set → no LLM call


def test_explain_uses_llm_when_enabled(monkeypatch):
    monkeypatch.setattr(api, "EXPLAIN_ENABLED", True)                    # pretend the flag is on
    monkeypatch.setattr(api, "ask_llm", lambda prompt: "fake reason")    # no real Ollama
    response = client.get("/recommend?watched=v1&k=3&explain=true")
    assert response.json()["explanation"]["text"] == "fake reason"


def test_response_includes_titles():
    data = client.get("/recommend?watched=v1&k=3").json()
    for video_id in ["v1"] + data["recommendations"]:
        assert video_id in data["titles"]     # every shown ID has a readable title


def test_list_videos():
    videos = client.get("/videos").json()
    assert len(videos) == 30
    assert {"id", "title"} <= set(videos[0])  # each entry has an id and a title
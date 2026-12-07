import recommender.explain as explain
from recommender.explain import build_prompt, similarity_label
import httpx


def test_prompt_includes_the_real_scores():
    prompt = build_prompt(["Python Basics"], "Dicts and Hash Maps", 1, 1, 0.4632)
    assert "Python Basics" in prompt
    assert '"Dicts and Hash Maps"' in prompt
    assert "1 of their 1 watched videos" in prompt
    assert "0.46" in prompt            # the real score is included
    assert "0.4632" not in prompt      # and rounded: "0.46" alone would also match inside "0.4632"
    assert "(moderate)" in prompt      # code labels the score; the LLM doesn't judge it
    assert "use only these facts" in prompt


# Only the failure path is tested automatically: a real LLM answer changes every run,
# so asserting on it would be flaky. The success path is checked by hand.
def test_ask_llm_returns_none_when_ollama_is_down(monkeypatch):
    def fake_post(*args, **kwargs):
        raise httpx.ConnectError("Ollama is not running")

    monkeypatch.setattr(explain.httpx, "post", fake_post)   # Ollama is never contacted
    assert explain.ask_llm("hi") is None


def test_similarity_label_boundaries():
    assert similarity_label(0.6) == "high"       # exactly 0.6 counts as high (>=)
    assert similarity_label(0.46) == "moderate"
    assert similarity_label(0.3) == "moderate"   # exactly 0.3 counts as moderate
    assert similarity_label(0.29) == "low"
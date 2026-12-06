import logging
import httpx


logger = logging.getLogger(__name__)

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2:1b"


def build_prompt(watched_titles, video_title, linked_count, total_watched, similarity):
    """Build a prompt that grounds the LLM in the recommender's real scores."""
    watched = ", ".join(watched_titles)
    return (
        f"A viewer watched: {watched}.\n"
        f'We recommended "{video_title}".\n'
        f"Facts: {linked_count} of their {total_watched} watched videos link to it; "
        f"topic similarity is {similarity:.2f} on a 0-1 scale.\n"
        "In one short sentence, explain why this is a good next video. "
        "Use only these facts."
    )


def ask_llm(prompt, timeout=30):
    """Send a prompt to the local Ollama server; return its answer, or None if it fails."""
    try:
        response = httpx.post(
            OLLAMA_URL,
            json={"model": MODEL, "prompt": prompt, "stream": False},
            timeout=timeout,
        )
        response.raise_for_status()
        return response.json()["response"].strip()
    except httpx.HTTPError as error:
        logger.warning("LLM explanation failed: %s", error)
        return None
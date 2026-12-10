"""Embed every video once and save the vectors to data/vectors.json.

Run: python -m recommender.precompute
Docker runs this at build time, so the API only reads a JSON file at startup.
"""
from sentence_transformers import SentenceTransformer

from recommender.embeddings import embed_all, load_texts, save_vectors

if __name__ == "__main__":
    model = SentenceTransformer("all-MiniLM-L6-v2")
    vectors_by_id = embed_all(load_texts("data/videos.json"), model)
    save_vectors(vectors_by_id, "data/vectors.json")
    print(f"Saved {len(vectors_by_id)} vectors to data/vectors.json")
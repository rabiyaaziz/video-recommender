from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")

titles = [
    "Python Dictionaries: store key-value pairs with fast lookup by key",
    "Hash Maps Explained: how key-value lookup works in constant time",
    "Lo-fi Beats: relaxing background music for studying",
    "Python Dictionaries: key-value storage with quick lookups by key",
]
vectors = model.encode(titles)

print("shape:", vectors.shape)
print("first 5 numbers of 'Python Dictionaries':", vectors[0][:5])
print("Dictionaries vs Hash Maps:", util.cos_sim(vectors[0], vectors[1]))
print("Dictionaries vs Lo-fi:   ", util.cos_sim(vectors[0], vectors[2]))
print("Dictionaries vs reworded copy:", util.cos_sim(vectors[0], vectors[3]))
import random
import time

from recommender.recommend import count_related, rank_sort, rank_heap, rank_bucket

from fastapi.testclient import TestClient
from recommender.api import app, cache


random.seed(42)          # same fake data every run (deterministic!)

NUM_VIDEOS = 10000
RELATED_PER_VIDEO = 50
NUM_WATCHED = 200
RUNS = 50                # repeat each test, then average

# 1. Build a fake catalog: v0 ... v9999, each with 50 random related videos
ids = []
for i in range(NUM_VIDEOS):
    ids.append("v" + str(i))

graph = {}
for video in ids:
    graph[video] = random.sample(ids, RELATED_PER_VIDEO)

# 2. Fake watch history, counted ONCE (not timed)
watched = random.sample(ids, NUM_WATCHED)
counts = count_related(watched, graph)
print("candidates (m):", len(counts))


# 3. Time only the ranking step
def time_it(rank, k):
    start = time.perf_counter()
    for run in range(RUNS):
        rank(counts, k)
    end = time.perf_counter()
    return (end - start) / RUNS * 1000      # average ms per run


for k in [10, None]:
    print("\nk =", k)
    print("sort:  ", round(time_it(rank_sort, k), 3), "ms")
    print("heap:  ", round(time_it(rank_heap, k), 3), "ms")
    print("bucket:", round(time_it(rank_bucket, k), 3), "ms")



# Cache benchmark: average 50 cache misses vs 50 cache hits
client = TestClient(app)
url = "/recommend?watched=v1,v4&k=5"
client.get(url)                       # warm-up: pay one-time startup costs first

start = time.perf_counter()
for run in range(RUNS):               # RUNS = 50, defined at the top of the file
    cache.clear()                     # empty the cache → every request recomputes
    client.get(url)
miss = (time.perf_counter() - start) / RUNS * 1000 # average ms per miss

start = time.perf_counter()
for run in range(RUNS):               # RUNS = 50
    client.get(url)                   # cache stays full → every request is a hit
hit = (time.perf_counter() - start) / RUNS * 1000 # average ms per hit

print(f"\ncache: miss {miss:.2f} ms, hit {hit:.2f} ms ({miss / hit:.1f}x faster)")
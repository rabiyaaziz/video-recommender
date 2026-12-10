# Start from a small Linux image with Python already installed (same version as your venv)
FROM python:3.15-slim

# All following commands run inside /app in the container
WORKDIR /app

# Install dependencies first, so Docker can reuse this step when only code changes
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Download the embedding model at build time, so the server doesn't download it on every start
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy the code and data last (they change most often)
COPY recommender/ recommender/
COPY data/ data/
# Compute the 30 video vectors once, at build time, so startup never loads the model
RUN python -m recommender.precompute

# Start the API. Cloud Run tells the app which port to use through $PORT (default 8080)
# exec replaces the shell with uvicorn, so it receives stop signals directly; sh -c is needed to read $PORT
CMD ["sh", "-c", "exec uvicorn recommender.api:app --host 0.0.0.0 --port ${PORT:-8080}"]
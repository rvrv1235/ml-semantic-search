import os
import glob
import json
import time
import uuid
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

# 1. Initialize Model
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Connect to Qdrant with Retry Logic
client = QdrantClient(host="qdrant", port=6333)
collection_name = "movies_collection"

print("Waiting for Qdrant to be ready...")
while True:
    try:
        client.get_collections()
        break
    except Exception:
        time.sleep(1)

# 3. Recreate Collection
if client.collection_exists(collection_name):
    client.delete_collection(collection_name)

client.create_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)
print(f"Collection '{collection_name}' ready.")

# 4. Load JSON Documents
documents, payloads = [], []
# Path used for Docker volume mounting
json_files = glob.glob("/app/data/*.json")

# Index on Title & list of genres
for file_path in json_files:
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
            items = data if isinstance(data, list) else [data]
            for item in items:
                # Handle cases where 'genre' might be missing or not a list
                title = item.get("title", "")
                genres = item.get("genre", [])

                if title:
                    # Convert list of genres to a space-separated string
                    genres_str = " ".join(genres) if isinstance(genres, list) else str(genres)
                    # Combine title and genre for the embedding text
                    combined_text = f"Title: {title}. Genres: {genres_str}"

                    documents.append(combined_text)
                    payloads.append(item)
    except Exception as e:
        print(f"Skipping {file_path}: {e}")

# 5. Generate Embeddings and Upsert
if documents:
    embeddings = model.encode(documents)
    points = [
        PointStruct(
            id=str(uuid.uuid4()), # Use UUIDs to avoid point collisions
            vector=embeddings[i].tolist(),
            payload=payloads[i]
        )
        for i in range(len(documents))
    ]
    # upload_points is more robust for batches in 2025
    client.upload_points(collection_name=collection_name, points=points)
    print(f"Indexed {len(points)} items from JSON data.")

# 6. Semantic Search
search_query = "adventure movies"
query_vector = model.encode(search_query).tolist()

search_results = client.query_points(
    collection_name=collection_name,
    query=query_vector,
    limit=3
)

if search_results.points:
    print(f"\nSearch Results for: '{search_query}'")
    for hit in search_results.points:
        title = hit.payload.get('title', 'Unknown')
        genre_list = hit.payload.get('genre', [])
        print(f"- {title} [{', '.join(genre_list)}] (Score: {hit.score:.4f})")
else:
    print("No search results found.")

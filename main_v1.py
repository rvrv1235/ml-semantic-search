import time
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

# 1. Initialize Model (384-dimensional vectors)
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Connect to Qdrant (waiting for service to be ready)
client = QdrantClient(host="qdrant", port=6333)
collection_name = "demo_collection"

# 3. Create Collection
client.recreate_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)

# 4. Data to Index
documents = [
    "The cat sits outside",
    "A man is playing guitar",
    "The new movie is awesome"
]
embeddings = model.encode(documents)

# 5. Upsert into Vector DB
points = [
    PointStruct(id=i, vector=embeddings[i].tolist(), payload={"text": documents[i]})
    for i in range(len(documents))
]
client.upsert(collection_name=collection_name, points=points)

# 6. Modern Semantic Search (2025 Recommended)
query = "A professional musician with an instrument"
query_vector = model.encode(query).tolist()

search_results = client.query_points(
    collection_name=collection_name,
    query=query_vector,
    limit=1
)

# Note: query_points returns a list under the 'points' attribute
for hit in search_results.points:
    print(f"Top Result: {hit.payload['text']} (Score: {hit.score})")

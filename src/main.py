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

# 2. Connect to Qdrant
client = QdrantClient(host="qdrant", port=6333)
collection_name = "movies_collection_2026"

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

# 4. Load & Process JSON Documents
documents, payloads = [], []
json_files = glob.glob("/app/data/*.json")

def format_for_embedding(item):
    """
    Improvisation: Converts entire payload into a readable paragraph.
    This helps the model understand relationships between different fields.
    """
    parts = []
    for key, value in item.items():
        if isinstance(value, list):
            value = ", ".join(map(str, value))
        parts.append(f"{key.capitalize()}: {value}")
    return ". ".join(parts)

for file_path in json_files:
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
            items = data if isinstance(data, list) else [data]
            for item in items:
                # Embed the entire structured payload
                combined_text = format_for_embedding(item)
                documents.append(combined_text)
                payloads.append(item)
    except Exception as e:
        print(f"Skipping {file_path}: {e}")

# 5. Generate Embeddings and Upsert
if documents:
    embeddings = model.encode(documents, show_progress_bar=True)
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=emb.tolist(),
            payload=pay
        )
        for emb, pay in zip(embeddings, payloads)
    ]
    client.upload_points(collection_name=collection_name, points=points)
    print(f"Indexed {len(points)} items.")

# 6. Improved Multi-Criteria Search
# You can now search by title, year, or specific extract content
search_queries = [
    "movies from 1900",
    "A story about a robbery in the woods", # Search by extract
    "The Great Train Robbery"               # Search by title
]

for query in search_queries:
    query_vector = model.encode(query).tolist()
    results = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=2
    )

    print(f"\n--- Results for: '{query}' ---")
    if results.points:
        for hit in results.points:
            p = hit.payload
            year = p.get('year', 'N/A')
            title = p.get('title', 'Unknown')
            # Truncate extract for display
            extract = p.get('extract', '')[:75] + "..."
            print(f"[{year}] {title} | Score: {hit.score:.4f}")
            print(f"   Extract: {extract}")
    else:
        print("No results found.")

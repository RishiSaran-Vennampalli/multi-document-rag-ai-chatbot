import json
import faiss
import numpy as np

# Load embedded chunks
with open("embedded_chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

# Extract embeddings
embeddings = np.array(
    [chunk["embedding"] for chunk in chunks],
    dtype="float32"
)

# Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

# Add embeddings to index
index.add(embeddings)

# Save index
faiss.write_index(index, "faiss_index.bin")

print("FAISS index created successfully!")
print("Total vectors:", index.ntotal)
print("Vector dimensions:", dimension)
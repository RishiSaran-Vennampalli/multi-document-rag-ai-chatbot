
import pymupdf
from google import genai
from dotenv import load_dotenv
import os
import json
import time

# Load API key
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("Gemini API key not found!")

client = genai.Client(api_key=api_key)

# 1. Extract and chunk PDF text
pdf = pymupdf.open("sample.pdf")

chunks = []
chunk_size = 1000
overlap = 200

for page_number, page in enumerate(pdf, start=1):
    text = page.get_text()
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end]

        if chunk_text.strip():
            chunks.append({
                "text": chunk_text,
                "page": page_number
            })

        start += chunk_size - overlap

pdf.close()

print("Total chunks:", len(chunks))

# 2. Generate embeddings in batches
embedded_chunks = []
batch_size = 50

for i in range(0, len(chunks), batch_size):
    batch = chunks[i:i + batch_size]
    texts = [chunk["text"] for chunk in batch]

    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=texts
    )

    for chunk, embedding in zip(batch, response.embeddings):
        embedded_chunks.append({
            "text": chunk["text"],
            "page": chunk["page"],
            "embedding": embedding.values
        })

    print(f"Processed {len(embedded_chunks)}/{len(chunks)} chunks")
    if i + batch_size < len(chunks):
         print("Waiting 40 seconds to respect API limits...")
         time.sleep(40)

# 3. Save results
with open("embedded_chunks.json", "w", encoding="utf-8") as file:
    json.dump(embedded_chunks, file)

print("\nEmbedding generation completed!")
print("Total embedded chunks:", len(embedded_chunks))


import os
import json
import time
import faiss
import numpy as np

from google import genai
from google.genai import types
from google.genai.errors import ServerError
from dotenv import load_dotenv


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found in .env file!")

client = genai.Client(api_key=api_key)


# ==========================================
# 2. LOAD FAISS INDEX
# ==========================================

if not os.path.exists("faiss_index.bin"):
    raise FileNotFoundError("FAISS index not found! Run build_index.py first.")

index = faiss.read_index("faiss_index.bin")


# ==========================================
# 3. LOAD EMBEDDED PDF CHUNKS
# ==========================================

if not os.path.exists("embedded_chunks.json"):
    raise FileNotFoundError("embedded_chunks.json not found!")

with open("embedded_chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

if index.ntotal != len(chunks):
    raise ValueError("FAISS index and embedded chunks count do not match!")

print("\nRAG CHATBOT READY!")
print("Total indexed chunks:", index.ntotal)


# ==========================================
# 4. GET USER QUESTION
# ==========================================

question = input("\nAsk a question about your PDF: ").strip()

if not question:
    raise ValueError("Please enter a valid question.")


# ==========================================
# 5. GENERATE QUESTION EMBEDDING
# ==========================================

print("\nConverting question into embedding...")

response = client.models.embed_content(
    model="gemini-embedding-001",
    contents=question,
    config=types.EmbedContentConfig(
        task_type="RETRIEVAL_QUERY"
    )
)

query_embedding = np.array(
    [response.embeddings[0].values],
    dtype="float32"
)


# ==========================================
# 6. RETRIEVE RELEVANT CHUNKS
# ==========================================

print("Searching PDF for relevant information...")

top_k = min(3, index.ntotal)

distances, indices = index.search(query_embedding, top_k)


# ==========================================
# 7. BUILD CONTEXT
# ==========================================

context_parts = []
sources = []

for rank, idx in enumerate(indices[0], start=1):

    if idx == -1:
        continue

    chunk = chunks[idx]

    page_number = chunk["page"]
    chunk_text = chunk["text"]

    context_parts.append(
        f"Source {rank} (PDF Page {page_number}):\n{chunk_text}"
    )

    sources.append({
        "rank": rank,
        "page": page_number,
        "distance": float(distances[0][rank - 1])
    })

context = "\n\n".join(context_parts)

if not context:
    raise RuntimeError("No relevant information found in the PDF.")


# ==========================================
# 8. PREPARE GEMINI PROMPT
# ==========================================

prompt = f"""
You are a helpful AI assistant that answers questions
using information from an uploaded PDF.

INSTRUCTIONS:

1. Answer using only the provided PDF context.
2. Do not invent or assume information.
3. If the answer is unavailable in the context, say:
   "I couldn't find this information in the uploaded PDF."
4. Explain the answer clearly and naturally.
5. Include relevant PDF page numbers as references.

PDF CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""


# ==========================================
# 9. GENERATE ANSWER WITH RETRY LOGIC
# ==========================================

print("\nGenerating answer using Gemini...")

answer = None

for attempt in range(3):

    try:
        answer = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        break

    except ServerError as error:

        if getattr(error, "code", None) != 503 or attempt == 2:
            raise

        wait_time = (attempt + 1) * 15

        print(
            f"Gemini temporarily unavailable. "
            f"Retrying in {wait_time} seconds..."
        )

        time.sleep(wait_time)


if answer is None or not answer.text:
    raise RuntimeError("Gemini failed to generate an answer.")


# ==========================================
# 10. DISPLAY FINAL ANSWER
# ==========================================

print("\n" + "=" * 55)
print("                 AI CHATBOT ANSWER")
print("=" * 55)

print("\n", answer.text)


# ==========================================
# 11. DISPLAY SOURCE REFERENCES
# ==========================================

print("\n" + "=" * 55)
print("                  SOURCE REFERENCES")
print("=" * 55)

for source in sources:

    print(
        f"\nSource {source['rank']}: "
        f"PDF Page {source['page']}"
    )

    print(
        f"Similarity distance: "
        f"{source['distance']:.4f}"
    )

print("\n" + "=" * 55)
print("RAG RESPONSE GENERATED SUCCESSFULLY!")
print("=" * 55)

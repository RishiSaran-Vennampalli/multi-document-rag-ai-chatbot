
import pymupdf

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

print("PDF processing completed!")
print("Total pages:", len(pymupdf.open("sample.pdf")))
print("Total chunks:", len(chunks))

print("\nFirst chunk:")
print(chunks[0]["text"])

print("\nSource page:", chunks[0]["page"])

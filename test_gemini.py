from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

client = genai.Client(api_key=api_key)

response = client.models.generate_content(
    model="gemini-4-hydrogen",
    contents="Explain machine learning in simple words"
)

print(response.text)

import os
from dotenv import load_dotenv
from google import genai

load_dotenv(override=True)

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

print("Loaded model:", repr(MODEL))

if not API_KEY:
    raise ValueError("Gemini API key not found")

client = genai.Client(api_key=API_KEY)

def generate_response(prompt):
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )
    return response.text
# triz_parser.py
import os
import re
import json
import time
import requests
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("GOOGLE_GENAI_API_KEY")
MODEL   = "gemini-1.5-flash"

def call_genai(prompt: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1/models/{MODEL}:generateContent"
    resp = requests.post(
        url,
        headers={"Content-Type": "application/json"},
        params={"key": API_KEY},
        json={"contents":[{"parts":[{"text": prompt}]}]}
    )
    resp.raise_for_status()
    data = resp.json()
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except Exception:
        return data.get("contents", [{}])[0].get("parts", [{}])[0].get("text", "")

def sanitize_json(raw: str) -> str:
    cleaned = re.sub(r"```(?:json)?\n?", "", raw)
    cleaned = re.sub(r"```", "", cleaned)
    return cleaned.strip()

def parse_triz(summary: str, mode: str) -> dict:
    if mode == "before":
        prompt = f"""
You are a TRIZ functional modeling expert.
From this SUMMARY, extract the *original* system model **before trimming**.
Include ALL useful and harmful interactions between components.
Return ONLY valid JSON EXACTLY matching the schema below (no explanatory text):

{{
  "components": ["Comp1","Comp2",...],
  "interactions": [
    {{"source":"CompA","target":"CompB","label":"action","type":"useful"|"harmful"|"insufficient"}},
    ...
  ]
}}

SUMMARY:
\"\"\"{summary}\"\"\"
"""
    else:
        prompt = f"""
You are a TRIZ functional modeling expert.
Apply TRIZ trimming to the SUMMARY and return a JSON describing the trimmed system (same schema).
Return ONLY valid JSON.
SUMMARY:
\"\"\"{summary}\"\"\"
"""

    for _ in range(2):
        raw = call_genai(prompt)
        js = sanitize_json(raw)
        try:
            return json.loads(js)
        except json.JSONDecodeError:
            time.sleep(0.5)
    raise ValueError(f"Could not parse TRIZ JSON for mode='{mode}'. Raw output starts:\n{raw[:1200]}")

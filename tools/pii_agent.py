import os
import re
from openai import OpenAI
from pydantic import BaseModel

raw_base = os.getenv("API_BASE", "http://localhost:11434/v1").rstrip("/")
api_base = raw_base if raw_base.endswith("/v1") else f"{raw_base}/v1"
client = OpenAI(api_key=os.getenv("API_KEY", "ollama_key"), base_url=api_base)


# 1. Enforce exact JSON structure via Pydantic
class PIIDetectionResult(BaseModel):
    detected_items: list[str]
    has_pii: bool


def pii_identification_agent(prompt: str, model: str) -> tuple[bool, str]:
    """
    Detects PII using qwen3:1.7b and deterministically redacts it in Python.
    Returns (has_pii, redacted_text).
    """
    print("Running the PII Identification Agent...")

    response = client.beta.chat.completions.parse(
        model=model,
        temperature=0.0,
        extra_body={"think": False},
        response_format=PIIDetectionResult,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict PII detector. Extract any private personal names (first, last, or full names in any language), "
                    "emails, phone numbers, Aadhaar, PAN, SSNs, credit cards, or physical addresses from <text>.\n"
                    "Do NOT flag famous/historical figures (e.g., Picasso, Abdul Kalam).\n"
                    "Examples:\n"
                    '<text>hello, how are you?</text> -> {"detected_items": [], "has_pii": false}\n'
                    '<text>my name is satyaki saha, email satyaki.saha@example.com</text> -> {"detected_items": ["satyaki saha", "satyaki.saha@example.com"], "has_pii": true}\n'
                    '<text>call me at 9830012345</text> -> {"detected_items": ["9830012345"], "has_pii": true}'
                ),
            },
            {"role": "user", "content": f"<text>{prompt}</text>"},
        ],
    )

    parsed = response.choices[0].message.parsed
    if isinstance(parsed, PIIDetectionResult):
        detected_items = parsed.detected_items
    elif isinstance(parsed, dict):
        detected_items = parsed.get("detected_items") or []
        if not isinstance(detected_items, list):
            detected_items = []
    else:
        detected_items = []

    redacted_text = prompt
    for item in sorted(
        (item for item in detected_items if isinstance(item, str) and item.strip()),
        key=len,
        reverse=True,
    ):
        redacted_text = re.sub(re.escape(item), "[REDACTED]", redacted_text, flags=re.IGNORECASE)

    has_pii = bool(detected_items) and (redacted_text != prompt)
    print(f"PII Detected: {has_pii} | Items: {detected_items} | Redacted: {redacted_text}")
    return has_pii, redacted_text

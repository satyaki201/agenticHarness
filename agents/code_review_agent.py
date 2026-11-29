from openai import OpenAI
import os
api_key = os.getenv("API_KEY","ollama_key")
api_base = os.getenv("API_BASE","http://localhost:11434/v1")
client = OpenAI(api_key=api_key, base_url=api_base)

def code_review_agent(prompt: str, model: str):
    print("Running the Code Review Agent...")
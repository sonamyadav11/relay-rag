"""Ask Groq which models THIS key can use.   python list_models.py"""
import requests

from llm import GroqClient

c = GroqClient()
r = requests.get(f"{c.base_url}/models", headers={"Authorization": f"Bearer {c.api_key}"}, timeout=30)
print("status:", r.status_code)
if r.status_code != 200:
    print(r.text[:300])
else:
    rows = sorted(r.json().get("data", []), key=lambda m: m["id"])
    for m in rows:
        print(f"{m['id']:<50} context={m.get('context_window')}")
    print(len(rows), "models available to your key")

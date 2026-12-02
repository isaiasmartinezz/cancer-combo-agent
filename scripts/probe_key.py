"""Which endpoint accepts a key slot's API key? Free read-only checks; no model is called.

Lists models (a free GET) on the Gemini API and on Vertex AI's keyed ("express") endpoint and
prints only the HTTP status and whether our model is listed. The key itself is never printed.
Usage: python -m scripts.probe_key --key 2
"""
import argparse
import os

import requests
from dotenv import load_dotenv

from ccagent.llm import settings
from ccagent.llm.guard import key_env

MODEL = settings.AGENT_MODEL
CHECKS = {
    "gemini-api": f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}",
    "vertex-express": f"https://aiplatform.googleapis.com/v1/publishers/google/models/{MODEL}",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", choices=sorted(settings.KEYS), default="2")
    args = parser.parse_args()
    load_dotenv()
    name = key_env(args.key)
    api_key = os.environ.get(name, "")
    if not api_key:
        raise SystemExit(f"{name} is not set in .env")
    for label, url in CHECKS.items():
        try:
            r = requests.get(url, headers={"x-goog-api-key": api_key}, timeout=20)
            note = r.json().get("error", {}).get("status", "") if r.status_code != 200 else "ok"
        except (requests.RequestException, ValueError) as e:
            print(f"{label:15} request failed: {type(e).__name__}")
            continue
        print(f"{label:15} HTTP {r.status_code}  {note}")


if __name__ == "__main__":
    main()

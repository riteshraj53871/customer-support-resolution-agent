"""Check the Groq key and the pinned model. Never prints the key.

Run:  python -m scripts.check_groq
"""
import json
import sys

import httpx

from app.config import settings

BASE = "https://api.groq.com/openai/v1"


def main() -> None:
    if not settings.groq_api_key:
        sys.exit("GROQ_API_KEY is empty. Fill it in .env first.")

    http = httpx.Client(
        base_url=BASE,
        headers={"Authorization": f"Bearer {settings.groq_api_key}"},
        timeout=30,
    )

    print("1) Key check: listing models...")
    r = http.get("/models")
    if r.status_code == 401:
        sys.exit("   401: the key was rejected. Re-check GROQ_API_KEY in .env.")
    r.raise_for_status()
    ids = sorted(m["id"] for m in r.json()["data"])
    print(f"   OK. {len(ids)} models available to this key:")
    for model_id in ids:
        print("    -", model_id)

    if not settings.groq_model:
        sys.exit("\nGROQ_MODEL is empty. Pick an id from the list above and put it in .env.")
    if settings.groq_model not in ids:
        sys.exit(f"\nGROQ_MODEL '{settings.groq_model}' is not in the list above.")

    print(f"\n2) Tool-calling check with {settings.groq_model} ...")
    body = {
        "model": settings.groq_model,
        "temperature": 0,
        "messages": [{"role": "user", "content": "What is the status of order 42?"}],
        "tool_choice": "auto",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_order",
                    "description": "Look up an order by its numeric id.",
                    "parameters": {
                        "type": "object",
                        "properties": {"order_id": {"type": "integer"}},
                        "required": ["order_id"],
                    },
                },
            }
        ],
    }
    r = http.post("/chat/completions", json=body)
    if r.status_code != 200:
        sys.exit(f"   FAILED (HTTP {r.status_code}): {r.text[:400]}")

    data = r.json()
    message = data["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    if not calls:
        print("   WARNING: the model answered in text instead of calling the tool:")
        print("   ", (message.get("content") or "")[:200])
        print("   Try a different model; this project needs reliable tool calling.")
        return

    call = calls[0]["function"]
    args = json.loads(call["arguments"])
    print(f"   tool call: {call['name']}({args})")
    ok = call["name"] == "get_order" and args.get("order_id") == 42
    print("   RESULT:", "PASS" if ok else "UNEXPECTED, review the output above")
    print("   usage:", data.get("usage"))


if __name__ == "__main__":
    main()

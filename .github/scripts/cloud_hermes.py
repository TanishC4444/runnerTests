"""Run inside GitHub Actions after Ollama and Hermes are ready."""

import json
import os
import urllib.request


objective = os.environ.get("OBJECTIVE", "").strip()
output = {"model": "hermes3:3b", "objective": objective}
try:
    body = json.dumps(
        {
            "model": "hermes3:3b",
            "stream": False,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a background analyst. Identify assumptions, risks, concrete steps, and alternatives. Be concise.",
                },
                {"role": "user", "content": objective},
            ],
            "options": {"temperature": 0.2, "num_predict": 600},
        }
    ).encode("utf-8")
    request = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        payload = json.loads(response.read().decode("utf-8"))
    output["result"] = payload.get("message", {}).get("content", "")
except Exception as error:
    output["error"] = str(error)

with open("hermes_result.json", "w", encoding="utf-8") as stream:
    json.dump(output, stream, ensure_ascii=False, indent=2)

if output.get("error"):
    raise SystemExit(output["error"])

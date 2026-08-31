"""Small background agent team: web research, local Hermes, Qwen synthesis."""

from __future__ import annotations

import json
import threading
import time
import uuid
from html.parser import HTMLParser
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlparse

import requests


GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class _DuckDuckGoParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.results: list[dict[str, str]] = []
        self.current: dict[str, str] | None = None
        self.capture = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        classes = values.get("class") or ""
        if tag == "a" and "result__a" in classes:
            href = values.get("href") or ""
            parsed = urlparse(href)
            redirect = parse_qs(parsed.query).get("uddg")
            self.current = {"title": "", "url": unquote(redirect[0]) if redirect else href, "snippet": ""}
            self.capture = "title"
        elif self.current is not None and "result__snippet" in classes:
            self.capture = "snippet"

    def handle_data(self, data: str) -> None:
        if self.current is not None and self.capture:
            self.current[self.capture] += data.strip() + " "

    def handle_endtag(self, tag: str) -> None:
        if self.current is None:
            return
        if tag == "a" and self.capture == "title":
            self.capture = ""
        elif tag in ("a", "div") and self.capture == "snippet":
            self.results.append({key: value.strip() for key, value in self.current.items()})
            self.current = None
            self.capture = ""


class WebResearcher:
    """Groq Compound Mini with only web search and page visiting enabled."""

    def __init__(self, api_key: str):
        self.api_key = api_key

    def research(self, request: str) -> str:
        response = requests.post(
            GROQ_URL,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Groq-Model-Version": "latest",
            },
            json={
                "model": "groq/compound-mini",
                "messages": [
                    {
                        "role": "system",
                        "content": "Research the request using current web sources. Be concise, include source URLs, and distinguish facts from inference.",
                    },
                    {"role": "user", "content": request},
                ],
                "compound_custom": {"tools": {"enabled_tools": ["web_search", "visit_website"]}},
            },
            timeout=120,
        )
        if not response.ok:
            return self._fallback(request, f"Groq search HTTP {response.status_code}")
        return (response.json()["choices"][0]["message"].get("content") or "No web result returned.").strip()

    @staticmethod
    def _fallback(request: str, reason: str) -> str:
        response = requests.get(
            "https://html.duckduckgo.com/html/",
            params={"q": request},
            headers={"User-Agent": "Mozilla/5.0 runnerTests/1.0"},
            timeout=30,
        )
        if not response.ok:
            raise RuntimeError(f"{reason}; fallback search returned HTTP {response.status_code}")
        parser = _DuckDuckGoParser()
        parser.feed(response.text)
        if not parser.results:
            raise RuntimeError(f"{reason}; fallback search returned no results")
        lines = [f"Fallback web results ({reason}):"]
        for item in parser.results[:5]:
            lines.append(f"- {item['title']} — {item['url']} — {item['snippet']}")
        return "\n".join(lines)


class HermesWorker:
    """Optional local analyst using Ollama's small Hermes 3 model."""

    def __init__(self, model: str = "hermes3:3b", url: str = "http://127.0.0.1:11434"):
        self.model = model
        self.url = url.rstrip("/")

    def status(self) -> dict:
        try:
            response = requests.get(f"{self.url}/api/tags", timeout=2)
            response.raise_for_status()
            models = [item.get("name", "") for item in response.json().get("models", [])]
            available = self.model in models or any(name.split(":")[0] == self.model.split(":")[0] for name in models)
            return {"ollama": True, "model": self.model, "available": available, "installed_models": models}
        except requests.RequestException:
            return {"ollama": False, "model": self.model, "available": False, "installed_models": []}

    def analyze(self, objective: str) -> str:
        status = self.status()
        if not status["available"]:
            return (
                f"Hermes unavailable. Install Ollama, start it, and run `ollama pull {self.model}`. "
                "The web researcher and Qwen synthesizer still completed this job."
            )
        response = requests.post(
            f"{self.url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are the local background analyst. Identify assumptions, risks, concrete steps, and useful alternatives. Stay concise.",
                    },
                    {"role": "user", "content": objective},
                ],
                "options": {"temperature": 0.2, "num_predict": 500},
            },
            timeout=180,
        )
        if not response.ok:
            raise RuntimeError(f"Hermes returned HTTP {response.status_code}: {response.text[:500]}")
        return (response.json().get("message", {}).get("content") or "No Hermes result returned.").strip()


class BackgroundAgentManager:
    """Runs independent researchers in parallel and synthesizes their work."""

    def __init__(
        self,
        web: WebResearcher,
        hermes: HermesWorker,
        synthesizer: Callable[[str], str],
    ):
        self.web = web
        self.hermes = hermes
        self.synthesizer = synthesizer
        self.jobs: dict[str, dict[str, Any]] = {}
        self.lock = threading.RLock()

    def submit(self, objective: str) -> dict:
        job_id = uuid.uuid4().hex[:8]
        job = {
            "id": job_id,
            "objective": objective,
            "status": "queued",
            "created_at": time.time(),
            "steps": [
                {"agent": "web", "status": "queued"},
                {"agent": "hermes", "status": "queued"},
                {"agent": "qwen_synthesizer", "status": "queued"},
            ],
            "result": None,
            "errors": [],
        }
        with self.lock:
            self.jobs[job_id] = job
        threading.Thread(target=self._run, args=(job_id,), daemon=True, name=f"agent-job-{job_id}").start()
        return self.get(job_id)

    def _set_step(self, job_id: str, agent: str, status: str) -> None:
        with self.lock:
            for step in self.jobs[job_id]["steps"]:
                if step["agent"] == agent:
                    step["status"] = status
            self.jobs[job_id]["status"] = "running"

    def _run(self, job_id: str) -> None:
        objective = self.jobs[job_id]["objective"]
        outputs: dict[str, str] = {}

        def run_agent(name: str, function: Callable[[str], str]) -> None:
            self._set_step(job_id, name, "running")
            try:
                outputs[name] = function(objective)
                self._set_step(job_id, name, "completed")
            except Exception as error:
                outputs[name] = f"Agent failed: {error}"
                with self.lock:
                    self.jobs[job_id]["errors"].append(f"{name}: {error}")
                self._set_step(job_id, name, "failed")

        workers = [
            threading.Thread(target=run_agent, args=("web", self.web.research), daemon=True),
            threading.Thread(target=run_agent, args=("hermes", self.hermes.analyze), daemon=True),
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=180)

        self._set_step(job_id, "qwen_synthesizer", "running")
        try:
            packet = json.dumps({"objective": objective, "agent_results": outputs}, ensure_ascii=False)[:18000]
            result = self.synthesizer(
                "Synthesize this multi-agent packet into a concise answer with findings, uncertainties, and next steps:\n" + packet
            )
            with self.lock:
                self.jobs[job_id]["result"] = result
                self.jobs[job_id]["status"] = "completed"
            self._set_step(job_id, "qwen_synthesizer", "completed")
            with self.lock:
                self.jobs[job_id]["status"] = "completed"
        except Exception as error:
            with self.lock:
                self.jobs[job_id]["errors"].append(f"qwen_synthesizer: {error}")
                self.jobs[job_id]["status"] = "failed"
            self._set_step(job_id, "qwen_synthesizer", "failed")
            with self.lock:
                self.jobs[job_id]["status"] = "failed"

    def get(self, job_id: str) -> dict:
        with self.lock:
            if job_id not in self.jobs:
                raise KeyError(f"Unknown job {job_id}")
            return json.loads(json.dumps(self.jobs[job_id]))

    def list(self) -> list[dict]:
        with self.lock:
            jobs = sorted(self.jobs.values(), key=lambda item: item["created_at"], reverse=True)
            return json.loads(json.dumps(jobs))

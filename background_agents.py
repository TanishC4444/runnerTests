"""Background teams: web research, GitHub-hosted Ollama agents, Qwen synthesis."""

from __future__ import annotations

import json
import io
import os
import threading
import time
import uuid
import zipfile
from html.parser import HTMLParser
from pathlib import Path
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


class CloudAgentWorker:
    """Dispatch allowlisted Ollama profiles exclusively to GitHub-hosted runners."""

    def __init__(
        self,
        token: str,
        repository: str = "TanishC4444/runnerTests",
        workflow: str = "agent_worker.yml",
        ref: str = "main",
        registry: Any | None = None,
    ):
        self.token = token
        self.owner, self.repo = repository.split("/", 1)
        self.workflow = workflow
        self.ref = ref
        self.registry = registry
        self.api = f"https://api.github.com/repos/{self.owner}/{self.repo}"

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def _request(self, method: str, path: str, **kwargs) -> Any:
        response = requests.request(method, self.api + path, headers=self._headers(), timeout=45, **kwargs)
        if not response.ok:
            raise RuntimeError(f"GitHub cloud worker returned HTTP {response.status_code}: {response.text[:500]}")
        return response.json() if response.content else {}

    def runs(self, limit: int = 8) -> list[dict]:
        payload = self._request(
            "GET",
            f"/actions/workflows/{self.workflow}/runs",
            params={"event": "workflow_dispatch", "per_page": max(1, min(limit, 20))},
        )
        return [
            {
                "id": run["id"],
                "title": run.get("display_title") or run.get("name"),
                "status": run.get("status"),
                "conclusion": run.get("conclusion"),
                "created_at": run.get("created_at"),
                "url": run.get("html_url"),
            }
            for run in payload.get("workflow_runs", [])
        ]

    def status(self) -> dict:
        try:
            return {
                "location": "github-hosted",
                "repository": f"{self.owner}/{self.repo}",
                "workflow": self.workflow,
                "models": [item["model"] for item in self.registry.enabled("agents")] if self.registry else ["hermes3:3b"],
                "available": True,
                "runs": self.runs(),
            }
        except Exception as error:
            return {
                "location": "github-hosted",
                "repository": f"{self.owner}/{self.repo}",
                "workflow": self.workflow,
                "models": [item["model"] for item in self.registry.enabled("agents")] if self.registry else ["hermes3:3b"],
                "available": False,
                "runs": [],
                "error": str(error),
            }

    def run(self, agent_id: str, objective: str) -> str:
        if self.registry:
            self.registry.agent(agent_id)
        cloud_job_id = uuid.uuid4().hex[:12]
        self._request(
            "POST",
            f"/actions/workflows/{self.workflow}/dispatches",
            json={
                "ref": self.ref,
                "inputs": {"job_id": cloud_job_id, "profile": agent_id, "objective": objective[:5000]},
            },
        )
        run = self._wait_for_run(cloud_job_id)
        if run.get("conclusion") != "success":
            raise RuntimeError(f"Cloud agent ended with {run.get('conclusion') or run.get('status')}: {run.get('html_url')}")
        artifacts = self._request("GET", f"/actions/runs/{run['id']}/artifacts").get("artifacts", [])
        artifact = next((item for item in artifacts if item.get("name") == f"agent-{cloud_job_id}"), None)
        if not artifact:
            raise RuntimeError(f"Cloud agent completed without its result artifact: {run.get('html_url')}")
        archive = requests.get(artifact["archive_download_url"], headers=self._headers(), timeout=60)
        archive.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(archive.content)) as zipped:
            payload = json.loads(zipped.read("agent_result.json").decode("utf-8"))
        if payload.get("error"):
            raise RuntimeError(f"Cloud agent failed: {payload['error']}")
        return str(payload.get("result") or "Cloud agent returned no analysis.").strip()

    def analyze(self, objective: str) -> str:
        """Compatibility shortcut for the original single Hermes worker."""
        return self.run("hermes_analyst", objective)

    def _wait_for_run(self, cloud_job_id: str) -> dict:
        deadline = time.time() + 1800
        title = f"Agent {cloud_job_id}"
        matched = None
        while time.time() < deadline:
            for run in self.runs(limit=20):
                if run.get("title") == title:
                    matched = run
                    break
            if matched and matched.get("status") == "completed":
                return matched
            time.sleep(5 if matched else 3)
        raise RuntimeError(f"Timed out waiting for GitHub cloud agent {cloud_job_id}")


CloudHermesWorker = CloudAgentWorker


class BackgroundAgentManager:
    """Runs independent researchers in parallel and synthesizes their work."""

    def __init__(
        self,
        web: WebResearcher,
        hermes: CloudAgentWorker,
        synthesizer: Callable[[str], str],
        registry: Any | None = None,
        storage_path: Path | None = None,
    ):
        self.web = web
        self.hermes = hermes
        self.synthesizer = synthesizer
        self.registry = registry
        self.storage_path = storage_path
        self.jobs: dict[str, dict[str, Any]] = {}
        self.lock = threading.RLock()
        self._load()

    def _load(self) -> None:
        if not self.storage_path or not self.storage_path.exists():
            return
        try:
            loaded = json.loads(self.storage_path.read_text(encoding="utf-8"))
            for job in loaded:
                if job.get("status") in ("queued", "running"):
                    job["status"] = "interrupted"
                    job.setdefault("errors", []).append("The local app stopped before this job was collected.")
            self.jobs = {job["id"]: job for job in loaded}
        except (OSError, json.JSONDecodeError, KeyError):
            self.jobs = {}

    def _save(self) -> None:
        if not self.storage_path:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self.storage_path.write_text(json.dumps(list(self.jobs.values()), ensure_ascii=False, indent=2), encoding="utf-8")

    def submit(self, objective: str, skill_id: str | None = None) -> dict:
        skill = None
        if self.registry:
            skill = self.registry.skills.get(skill_id) if skill_id else self.registry.skill_for(objective)
            if not skill or not skill.get("enabled") or not skill.get("agents"):
                skill = self.registry.skills.get("deep_research")
        cloud_agents = list(skill.get("agents", [])) if skill else ["hermes"]
        use_web = bool(skill.get("use_web", True)) if skill else True
        job_id = uuid.uuid4().hex[:8]
        steps = ([{"agent": "web", "status": "queued"}] if use_web else []) + [
            {"agent": agent_id, "status": "queued"} for agent_id in cloud_agents
        ] + [{"agent": "qwen_synthesizer", "status": "queued"}]
        job = {
            "id": job_id,
            "objective": objective,
            "status": "queued",
            "created_at": time.time(),
            "skill": skill.get("id") if skill else "legacy_team",
            "steps": steps,
            "result": None,
            "errors": [],
        }
        with self.lock:
            self.jobs[job_id] = job
            self._save()
        threading.Thread(target=self._run, args=(job_id,), daemon=True, name=f"agent-job-{job_id}").start()
        return self.get(job_id)

    def _set_step(self, job_id: str, agent: str, status: str) -> None:
        with self.lock:
            for step in self.jobs[job_id]["steps"]:
                if step["agent"] == agent:
                    step["status"] = status
            self.jobs[job_id]["status"] = "running"
            self._save()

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

        job = self.jobs[job_id]
        cloud_ids = [step["agent"] for step in job["steps"] if step["agent"] not in ("web", "qwen_synthesizer")]
        workers = []
        if any(step["agent"] == "web" for step in job["steps"]):
            workers.append(threading.Thread(target=run_agent, args=("web", self.web.research), daemon=True))
        for agent_id in cloud_ids:
            function = self.hermes.analyze if agent_id == "hermes" else lambda request, profile=agent_id: self.hermes.run(profile, request)
            workers.append(threading.Thread(target=run_agent, args=(agent_id, function), daemon=True))
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=1800)

        self._set_step(job_id, "qwen_synthesizer", "running")
        try:
            packet = json.dumps({"objective": objective, "agent_results": outputs}, ensure_ascii=False)[:18000]
            result = self.synthesizer(
                "Synthesize this multi-agent packet into a concise answer with findings, uncertainties, and next steps:\n" + packet
            )
            with self.lock:
                self.jobs[job_id]["result"] = result
                self.jobs[job_id]["status"] = "completed"
                self._save()
            self._set_step(job_id, "qwen_synthesizer", "completed")
            with self.lock:
                self.jobs[job_id]["status"] = "completed"
                self._save()
        except Exception as error:
            with self.lock:
                self.jobs[job_id]["errors"].append(f"qwen_synthesizer: {error}")
                self.jobs[job_id]["status"] = "failed"
                self._save()
            self._set_step(job_id, "qwen_synthesizer", "failed")
            with self.lock:
                self.jobs[job_id]["status"] = "failed"
                self._save()

    def get(self, job_id: str) -> dict:
        with self.lock:
            if job_id not in self.jobs:
                raise KeyError(f"Unknown job {job_id}")
            return json.loads(json.dumps(self.jobs[job_id]))

    def list(self) -> list[dict]:
        with self.lock:
            jobs = sorted(self.jobs.values(), key=lambda item: item["created_at"], reverse=True)
            return json.loads(json.dumps(jobs))

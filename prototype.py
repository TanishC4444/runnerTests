"""Minimal chat + GitHub MCP prototype.

Run `python3 prototype.py --check`, then `python3 prototype.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import requests

from background_agents import BackgroundAgentManager, CloudAgentWorker, WebResearcher
from dashboard_server import DashboardServer
from github_mcp import GitHubConnectionError, GitHubGateway, Tool
from mcp_hub import MCPHub
from runtime_registry import RuntimeRegistry
from speech_output import SpeechOutput


ROOT = Path(__file__).resolve().parent
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "qwen/qwen3.6-27b"
MAX_TOOL_STEPS = 3


def load_env(path: Path = ROOT / ".env") -> None:
    """Load .env without replacing values already exported by the user."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def compact_result(value: Any, limit: int = 6000) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + "…"


class PrototypeAgent:
    """One model loop with a deliberately small per-turn tool catalog."""

    def __init__(self, github: Any, api_key: str, model: str = DEFAULT_MODEL, registry: RuntimeRegistry | None = None):
        self.github = github
        self.api_key = api_key
        self.model = model
        self.history: list[dict] = []
        self.web = WebResearcher(api_key)
        self.background: BackgroundAgentManager | None = None
        self.registry = registry

    def attach_background(self, manager: BackgroundAgentManager) -> None:
        self.background = manager

    @staticmethod
    def _is_github_request(text: str) -> bool:
        words = set(re.findall(r"[a-z0-9]+", text.lower()))
        return bool(words & {"github", "repo", "repos", "repository", "commit", "branch", "issue", "workflow", "actions", "pull", "readme"})

    @staticmethod
    def _wants_web(text: str) -> bool:
        lowered = text.lower()
        words = set(re.findall(r"[a-z0-9]+", lowered))
        return "search the web" in lowered or "look up online" in lowered or bool(words & {"today", "current", "news", "online", "web"})

    @staticmethod
    def _wants_background(text: str) -> bool:
        lowered = text.lower()
        return any(phrase in lowered for phrase in ("multi agent", "multi-agent", "in the background", "in parallel", "use agents", "deep research"))

    @staticmethod
    def _score(tool: Tool, request: str) -> int:
        haystack = f"{tool.name.replace('_', ' ')} {tool.description}".lower()
        ignored = {"github", "please", "what", "which", "show", "tell", "about", "from", "with", "that", "this"}
        words = {word for word in re.findall(r"[a-z0-9]+", request.lower()) if len(word) > 2 and word not in ignored}
        tool_words = set(re.findall(r"[a-z0-9]+", haystack))
        score = 2 * len(words & tool_words)
        aliases = (
            ({"me", "my", "username", "profile", "account"}, {"get_me"}),
            ({"repo", "repos", "repository", "repositories"}, {"search_repositories"}),
            ({"file", "read", "readme", "directory", "folder", "code"}, {"get_file_contents", "search_code"}),
            ({"workflow", "action", "actions", "run", "runs", "ci"}, {"actions_get", "actions_list", "get_job_logs"}),
            ({"issue", "issues"}, {"issue_read", "list_issues", "search_issues"}),
            ({"pull", "pr", "request"}, {"pull_request_read", "list_pull_requests", "search_pull_requests"}),
            ({"commit", "commits"}, {"get_commit", "list_commits", "search_commits"}),
        )
        for triggers, names in aliases:
            if words & triggers and tool.name in names:
                score += 12
        lowered = request.lower()
        create_intent = bool(words & {"create", "make", "add", "new", "open"})
        update_intent = bool(words & {"update", "edit", "change", "write", "push"})
        delete_intent = bool(words & {"delete", "remove"})
        list_intent = bool(words & {"list", "show", "latest", "recent", "find", "search"})
        if words & {"repo", "repos", "repository", "repositories"}:
            if create_intent and tool.name == "create_repository":
                score += 30
            elif list_intent and tool.name == "search_repositories":
                score += 20
        if words & {"file", "read", "readme", "directory", "folder", "contents"}:
            if words & {"read", "readme", "contents", "directory"} and tool.name == "get_file_contents":
                score += 30
            elif (create_intent or update_intent) and tool.name == "create_or_update_file":
                score += 30
            elif delete_intent and tool.name == "delete_file":
                score += 30
        if words & {"workflow", "action", "actions", "run", "runs", "ci"}:
            if list_intent and tool.name == "actions_list":
                score += 25
            elif tool.name == "actions_get":
                score += 10
        if words & {"issue", "issues"}:
            if (create_intent or update_intent) and tool.name == "issue_write":
                score += 30
            elif list_intent and tool.name in {"list_issues", "search_issues"}:
                score += 20
        if words & {"pull", "pr", "request"}:
            if create_intent and tool.name == "create_pull_request":
                score += 30
            elif list_intent and tool.name == "list_pull_requests":
                score += 20
        if any(word in lowered for word in ("create", "update", "write", "open", "close", "merge")) and not tool.read_only:
            score += 3
        return score

    def select_tools(self, request: str, limit: int = 1) -> list[Tool]:
        tools = self.github.tools()
        ranked = sorted(tools, key=lambda tool: (-self._score(tool, request), tool.name))
        positive = [tool for tool in ranked if self._score(tool, request) > 0]
        request_words = set(re.findall(r"[a-z0-9]+", request.lower()))
        context_names = set()
        if request_words & {"me", "my", "username", "profile", "account"}:
            context_names.add("get_me")
        if request_words & {"repo", "repos", "repository", "repositories"}:
            context_names.update(("search_repositories", "list_my_repositories"))
        context = [tool for tool in tools if tool.name in context_names]
        chosen = []
        for tool in positive + context:
            if tool.name not in {item.name for item in chosen}:
                chosen.append(tool)
        if chosen:
            return chosen[:limit]
        return []

    def _completion(self, messages: list[dict], tools: list[Tool]) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
            "max_completion_tokens": 350,
            "reasoning_effort": "none",
        }
        if tools:
            payload["tools"] = [tool.openai_schema() for tool in tools]
            payload["tool_choice"] = "auto"
        response = requests.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=90,
        )
        if not response.ok:
            raise RuntimeError(f"Groq returned HTTP {response.status_code}: {response.text[:700]}")
        return response.json()["choices"][0]["message"]

    @staticmethod
    def _confirm(tool: Tool, arguments: dict) -> bool:
        if tool.read_only:
            return True
        print(f"\nApproval required for MCP write: {tool.name}")
        print(json.dumps(arguments, indent=2))
        return input("Run this write? [y/N] ").strip().lower() in ("y", "yes")

    def ask(self, text: str) -> str:
        skill = self.registry.skill_for(text) if self.registry else None
        if self.background and self._wants_background(text):
            job = self.background.submit(text, skill.get("id") if skill else None)
            return f"Started {job['skill']} job {job['id']}. Use /jobs to check it and /result {job['id']} when it finishes."
        if self._wants_web(text) and not self._is_github_request(text):
            return self.web.research(text)
        selected = self.select_tools(text)
        by_name = {tool.name: tool for tool in selected}
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a concise assistant with guarded MCP tools. Use a supplied tool whenever the user asks for facts or actions it can provide. "
                    "Never invent tool results. Ask one short question if required arguments are missing. "
                    "Writes require confirmation in the host application. Reply in plain text without Markdown. "
                    "When a tool returns a list, summarize at most the three most relevant items and finish every item cleanly. "
                    + (f"Active runtime skill: {skill['name']}. {skill['instructions']}" if skill else "")
                ),
            },
            *[
                {"role": item["role"], "content": str(item.get("content", ""))[:800]}
                for item in self.history[-4:]
            ],
            {"role": "user", "content": text},
        ]
        for _ in range(MAX_TOOL_STEPS):
            message = self._completion(messages, selected)
            calls = message.get("tool_calls") or []
            if not calls:
                answer = (message.get("content") or "I could not form a response.").strip()
                self.history.extend([{"role": "user", "content": text}, {"role": "assistant", "content": answer}])
                return answer
            messages.append(message)
            for call in calls:
                function = call["function"]
                name = function["name"]
                tool = by_name.get(name)
                if not tool:
                    result = {"error": f"Tool {name} was not offered"}
                else:
                    raw = function.get("arguments") or "{}"
                    arguments = raw if isinstance(raw, dict) else json.loads(raw)
                    if not self._confirm(tool, arguments):
                        result = {"cancelled": True, "message": "The user did not approve this write."}
                    else:
                        try:
                            result = self.github.call(name, arguments)
                        except Exception as error:
                            result = {"error": str(error)}
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": compact_result(result)})
        return "I stopped after three tool steps to avoid a loop. Try a more specific request."

    def synthesize(self, text: str) -> str:
        message = self._completion(
            [
                {
                    "role": "system",
                    "content": (
                        "Synthesize only the supplied agent results. Never fill missing facts from memory. "
                        "Preserve useful source URLs, flag uncertainty, and state clearly when an agent was unavailable."
                    ),
                },
                {"role": "user", "content": text},
            ],
            [],
        )
        return (message.get("content") or "No synthesis returned.").strip()


def require(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"Missing {name}. Copy .env.example to .env and add it.")
    return value


def main() -> None:
    load_env()
    parser = argparse.ArgumentParser(description="Small GitHub MCP prototype")
    parser.add_argument("--check", action="store_true", help="Verify GitHub REST and MCP connectivity")
    args = parser.parse_args()

    registry = RuntimeRegistry()
    github_config = registry.mcps["github"]
    token = os.environ.get("GITHUB_TOKEN") or require(github_config.get("auth_env", "GH_TOKEN"))
    github = GitHubGateway(token, os.environ.get("GITHUB_MCP_TOOLSETS", github_config.get("toolsets", "context,repos,issues,pull_requests,actions")))
    gateway = MCPHub(github, registry)
    cloud = CloudAgentWorker(
        token,
        os.environ.get("AGENT_REPOSITORY", os.environ.get("HERMES_REPOSITORY", "TanishC4444/runnerTests")),
        os.environ.get("AGENT_WORKFLOW", "agent_worker.yml"),
        registry=registry,
    )
    if args.check:
        result = gateway.check()
        result["cloud_agents"] = cloud.status()
        result["registry"] = registry.public_status()
        print(json.dumps(result, indent=2))
        if result["mode"] != "mcp":
            raise SystemExit(2)
        return

    agent = PrototypeAgent(
        gateway,
        require("GROQ_API_KEY"),
        os.environ.get("GROQ_MODEL", DEFAULT_MODEL),
        registry,
    )
    background = BackgroundAgentManager(
        agent.web,
        cloud,
        agent.synthesize,
        registry=registry,
        storage_path=ROOT / "runtime_data" / "jobs.json",
    )
    agent.attach_background(background)
    tts_enabled = os.environ.get("TTS_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")
    try:
        tts_rate = int(os.environ.get("TTS_RATE", "195"))
    except ValueError:
        tts_rate = 195
    speech = SpeechOutput(
        enabled=tts_enabled,
        voice=os.environ.get("TTS_VOICE", ""),
        rate=tts_rate,
    )
    check = gateway.check()
    print(f"GitHub connected as {check['github_user']} via {check['mode']} ({check['tool_count']} tools).")
    dashboard = DashboardServer(
        background,
        gateway,
        cloud,
        registry,
        speech,
        port=int(os.environ.get("DASHBOARD_PORT", "8765")),
    )
    dashboard.start()
    print(f"Dashboard: http://127.0.0.1:{dashboard.port}")
    from voice_input import VoiceInput, VoiceInputError

    voice: VoiceInput | None = None
    print("Type normally, press Enter on an empty prompt to speak, or use /help. Replies speak automatically.")
    try:
        while True:
            try:
                text = input("\nYou (type or Enter=voice): ").strip()
            except EOFError:
                return
            speech.stop()
            if not text:
                if voice is None:
                    voice = VoiceInput(ROOT / "model")
                print("Listening…", flush=True)
                text = voice.listen()
                if not text:
                    print("I did not catch that. Try again.")
                    continue
                print(f"You (voice): {text}")
            if text in ("/quit", "/exit"):
                return
            if text == "/help":
                print("Enter=voice/interrupt · /mute · /unmute · /tools · /mcps · /skills · /agents · /run SKILL REQUEST · /jobs · /result JOB_ID · /quit")
                continue
            if text == "/mute":
                speech.set_enabled(False)
                print("Spoken replies muted.")
                continue
            if text == "/unmute":
                speech.set_enabled(True)
                print("Spoken replies enabled." if speech.available else "Text-to-speech is unavailable on this system.")
                speech.speak("Spoken replies enabled.")
                continue
            if text == "/tools":
                print("\n".join(tool.name for tool in gateway.tools()))
                continue
            if text == "/mcps":
                print("\n".join(f"{item['id']} · {item['name']}" for item in registry.enabled("mcps")))
                continue
            if text == "/skills":
                print("\n".join(f"{item['id']} · {item['name']} · agents: {', '.join(item['agents']) or 'foreground only'}" for item in registry.enabled("skills")))
                continue
            if text == "/agents":
                print("\n".join(f"{item['id']} · {item['model']} · GitHub-hosted" for item in registry.enabled("agents")))
                continue
            if text.startswith("/run "):
                parts = text.split(maxsplit=2)
                if len(parts) < 3 or parts[1] not in registry.skills:
                    print("Use /run SKILL REQUEST. Run /skills to see valid skill ids.")
                else:
                    job = background.submit(parts[2], parts[1])
                    message = f"Started {job['skill']} job {job['id']}."
                    print(message)
                    speech.speak(message)
                continue
            if text == "/jobs":
                jobs = background.list()
                print("No background jobs." if not jobs else "\n".join(f"{job['id']} · {job['status']} · {job['objective']}" for job in jobs))
                continue
            if text.startswith("/result "):
                try:
                    job = background.get(text.split(maxsplit=1)[1])
                    message = job["result"] or json.dumps(job, indent=2)
                    print(message)
                    speech.speak(message)
                except KeyError as error:
                    print(error)
                continue
            try:
                answer = agent.ask(text)
                print(f"\nAssistant: {answer}")
                speech.speak(answer)
            except (RuntimeError, GitHubConnectionError, VoiceInputError, requests.RequestException, json.JSONDecodeError) as error:
                print(f"\nError: {error}")
    except KeyboardInterrupt:
        print()
    finally:
        if voice is not None:
            voice.close()
        speech.close()
        dashboard.stop()


if __name__ == "__main__":
    main()

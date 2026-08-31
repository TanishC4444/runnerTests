"""Validated, file-backed definitions for MCPs, skills, and cloud agents."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
NAME = re.compile(r"^[a-z][a-z0-9_-]{1,39}$")


class RegistryError(ValueError):
    pass


class RuntimeRegistry:
    """Loads small JSON registries and rejects unsafe or malformed entries."""

    def __init__(self, directory: Path = ROOT / "config"):
        self.directory = directory
        self.mcps = self._load("mcps.json", self._validate_mcp)
        self.skills = self._load("skills.json", self._validate_skill)
        self.agents = self._load("agents.json", self._validate_agent)
        self._validate_links()

    def _validate_links(self) -> None:
        for skill in self.skills.values():
            missing_agents = [item for item in skill.get("agents", []) if item not in self.agents]
            missing_mcps = [item for item in skill.get("mcp_servers", []) if item not in self.mcps]
            if missing_agents or missing_mcps:
                raise RegistryError(
                    f"Skill {skill['id']} has missing agents {missing_agents} or MCPs {missing_mcps}"
                )

    def _load(self, filename: str, validator) -> dict[str, dict[str, Any]]:
        path = self.directory / filename
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RegistryError(f"Could not load {path}: {error}") from error
        if not isinstance(payload, list):
            raise RegistryError(f"{path} must contain a JSON list")
        result = {}
        for item in payload:
            validator(item, path)
            if item["id"] in result:
                raise RegistryError(f"Duplicate id {item['id']} in {path}")
            result[item["id"]] = item
        return result

    @staticmethod
    def _base(item: Any, path: Path) -> None:
        if not isinstance(item, dict) or not NAME.fullmatch(str(item.get("id", ""))):
            raise RegistryError(f"Every item in {path} needs a safe id")
        if not isinstance(item.get("enabled"), bool):
            raise RegistryError(f"{item['id']} in {path} needs enabled=true or false")

    @classmethod
    def _validate_mcp(cls, item: Any, path: Path) -> None:
        cls._base(item, path)
        url = str(item.get("url", ""))
        if not (url.startswith("https://") or url.startswith("http://127.0.0.1:") or url.startswith("http://localhost:")):
            raise RegistryError(f"MCP {item['id']} must use HTTPS or localhost")
        if item.get("auth_env") and not re.fullmatch(r"[A-Z][A-Z0-9_]*", item["auth_env"]):
            raise RegistryError(f"MCP {item['id']} has an invalid auth_env")

    @classmethod
    def _validate_skill(cls, item: Any, path: Path) -> None:
        cls._base(item, path)
        for key in ("triggers", "agents", "mcp_servers"):
            if not isinstance(item.get(key, []), list):
                raise RegistryError(f"Skill {item['id']} needs a {key} list")
        if not isinstance(item.get("instructions", ""), str):
            raise RegistryError(f"Skill {item['id']} needs text instructions")
        if not isinstance(item.get("use_web", False), bool):
            raise RegistryError(f"Skill {item['id']} needs use_web=true or false")

    @classmethod
    def _validate_agent(cls, item: Any, path: Path) -> None:
        cls._base(item, path)
        if item.get("backend") != "github_ollama":
            raise RegistryError(f"Agent {item['id']} uses unsupported backend {item.get('backend')}")
        if not re.fullmatch(r"[a-zA-Z0-9._-]+:[a-zA-Z0-9._-]+", str(item.get("model", ""))):
            raise RegistryError(f"Agent {item['id']} needs a pinned Ollama model tag")
        tokens = item.get("max_tokens")
        if not isinstance(tokens, int) or not 64 <= tokens <= 1200:
            raise RegistryError(f"Agent {item['id']} max_tokens must be from 64 to 1200")

    def enabled(self, kind: str) -> list[dict[str, Any]]:
        source = getattr(self, kind)
        return [dict(item) for item in source.values() if item["enabled"]]

    def skill_for(self, request: str) -> dict[str, Any] | None:
        lowered = request.lower()
        matches = []
        for skill in self.enabled("skills"):
            score = sum(1 for trigger in skill.get("triggers", []) if trigger.lower() in lowered)
            if score:
                matches.append((score, skill["id"], skill))
        return sorted(matches, key=lambda row: (-row[0], row[1]))[0][2] if matches else None

    def agent(self, agent_id: str) -> dict[str, Any]:
        agent = self.agents.get(agent_id)
        if not agent or not agent["enabled"]:
            raise RegistryError(f"Cloud agent {agent_id} is not enabled")
        return dict(agent)

    def public_status(self) -> dict[str, list[dict[str, Any]]]:
        def clean(items: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
            return [{key: item.get(key) for key in keys} for item in items]

        return {
            "mcps": clean(self.enabled("mcps"), ("id", "name", "url", "auth_env")),
            "skills": clean(self.enabled("skills"), ("id", "name", "agents", "mcp_servers")),
            "agents": clean(self.enabled("agents"), ("id", "name", "model", "role", "backend")),
        }

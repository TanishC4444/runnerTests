"""Small, dependable GitHub integration for the prototype.

The preferred path is GitHub's hosted MCP server.  A tiny REST fallback keeps
the basic read tools usable when the hosted MCP service is unavailable or the
account is not entitled to it.
"""

from __future__ import annotations

import base64
import json
import threading
from dataclasses import dataclass
from typing import Any

import requests


MCP_URL = "https://api.githubcopilot.com/mcp/"
GITHUB_API = "https://api.github.com"
DEFAULT_TOOLSETS = "context,repos,issues,pull_requests,actions"


class GitHubConnectionError(RuntimeError):
    pass


def _decode_mcp(response: requests.Response) -> dict:
    """Decode either JSON or Streamable HTTP's SSE response."""
    content_type = response.headers.get("Content-Type", "")
    if "text/event-stream" not in content_type:
        return response.json() if response.content else {}

    messages = []
    for line in response.text.splitlines():
        if not line.startswith("data:"):
            continue
        raw = line[5:].strip()
        if not raw:
            continue
        try:
            messages.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
    return messages[-1] if messages else {}


class GitHubMCPClient:
    """Stateful Streamable HTTP client for GitHub's official MCP server."""

    def __init__(self, token: str, toolsets: str = DEFAULT_TOOLSETS):
        if not token:
            raise GitHubConnectionError("GH_TOKEN or GITHUB_TOKEN is required")
        self.token = token
        self.toolsets = toolsets
        self.session = requests.Session()
        self.session_id: str | None = None
        self.request_id = 0
        self.lock = threading.RLock()

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "MCP-Protocol-Version": "2025-03-26",
            "X-MCP-Toolsets": self.toolsets,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        return headers

    def _post(self, payload: dict, timeout: int = 45) -> dict:
        response = self.session.post(MCP_URL, headers=self._headers(), json=payload, timeout=timeout)
        if not response.ok:
            detail = response.text.strip()[:500]
            raise GitHubConnectionError(f"GitHub MCP returned HTTP {response.status_code}: {detail}")
        return _decode_mcp(response)

    def connect(self, force: bool = False) -> None:
        with self.lock:
            if self.session_id and not force:
                return
            if force:
                self.session.close()
                self.session = requests.Session()
                self.session_id = None
            self.request_id += 1
            response = self.session.post(
                MCP_URL,
                headers=self._headers(),
                json={
                    "jsonrpc": "2.0",
                    "id": self.request_id,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "clientInfo": {"name": "runner-tests-prototype", "version": "1.0"},
                    },
                },
                timeout=45,
            )
            if not response.ok:
                raise GitHubConnectionError(
                    f"GitHub MCP initialize returned HTTP {response.status_code}: {response.text.strip()[:500]}"
                )
            payload = _decode_mcp(response)
            if payload.get("error"):
                raise GitHubConnectionError(f"GitHub MCP initialize failed: {payload['error']}")
            self.session_id = response.headers.get("Mcp-Session-Id")
            self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, timeout=20)

    def rpc(self, method: str, params: dict | None = None, timeout: int = 120) -> Any:
        with self.lock:
            self.connect()
            self.request_id += 1
            payload = self._post(
                {"jsonrpc": "2.0", "id": self.request_id, "method": method, "params": params or {}},
                timeout=timeout,
            )
            if payload.get("error"):
                raise GitHubConnectionError(f"GitHub MCP {method} failed: {payload['error']}")
            return payload.get("result", {})

    def list_tools(self) -> list[dict]:
        return self.rpc("tools/list").get("tools", [])

    def call(self, name: str, arguments: dict) -> dict:
        return self.rpc("tools/call", {"name": name, "arguments": arguments})


@dataclass
class Tool:
    name: str
    description: str
    schema: dict
    read_only: bool

    def openai_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.schema,
            },
        }


class GitHubGateway:
    """MCP-first GitHub tools with an honest, limited REST fallback."""

    FALLBACK_TOOLS = {
        "get_me": Tool(
            "get_me",
            "Get the authenticated GitHub user's profile.",
            {"type": "object", "properties": {}, "additionalProperties": False},
            True,
        ),
        "list_my_repositories": Tool(
            "list_my_repositories",
            "List repositories visible to the authenticated GitHub user.",
            {"type": "object", "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 100}}, "additionalProperties": False},
            True,
        ),
        "get_file_contents": Tool(
            "get_file_contents",
            "Read one text file or list one directory in a GitHub repository.",
            {
                "type": "object",
                "properties": {
                    "owner": {"type": "string"},
                    "repo": {"type": "string"},
                    "path": {"type": "string"},
                    "ref": {"type": "string"},
                },
                "required": ["owner", "repo", "path"],
                "additionalProperties": False,
            },
            True,
        ),
    }

    def __init__(self, token: str, toolsets: str = DEFAULT_TOOLSETS):
        self.token = token
        self.mcp = GitHubMCPClient(token, toolsets)
        self._tools: dict[str, Tool] | None = None
        self.mode = "not checked"
        self.last_error = ""

    def _rest(self, method: str, path: str, **kwargs) -> Any:
        response = requests.request(
            method,
            GITHUB_API + path,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            timeout=30,
            **kwargs,
        )
        if not response.ok:
            raise GitHubConnectionError(f"GitHub API returned HTTP {response.status_code}: {response.text[:500]}")
        return response.json() if response.content else {}

    def tools(self, refresh: bool = False) -> list[Tool]:
        if self._tools is not None and not refresh:
            return list(self._tools.values())
        try:
            advertised = self.mcp.list_tools()
            tools = {}
            for item in advertised:
                annotations = item.get("annotations") or {}
                tools[item["name"]] = Tool(
                    item["name"],
                    item.get("description", "GitHub MCP tool"),
                    item.get("inputSchema") or {"type": "object", "properties": {}},
                    bool(annotations.get("readOnlyHint")),
                )
            if not tools:
                raise GitHubConnectionError("GitHub MCP advertised no tools")
            self._tools = tools
            self.mode = "mcp"
            self.last_error = ""
        except (requests.RequestException, GitHubConnectionError, ValueError) as error:
            self._tools = dict(self.FALLBACK_TOOLS)
            self.mode = "rest fallback"
            self.last_error = str(error)
        return list(self._tools.values())

    def call(self, name: str, arguments: dict) -> Any:
        tools = {tool.name: tool for tool in self.tools()}
        if name not in tools:
            raise GitHubConnectionError(f"Unknown GitHub tool: {name}")
        if self.mode == "mcp":
            return self.mcp.call(name, arguments)
        if name == "get_me":
            return self._rest("GET", "/user")
        if name == "list_my_repositories":
            limit = max(1, min(int(arguments.get("limit", 20)), 100))
            return self._rest("GET", "/user/repos", params={"per_page": limit, "sort": "updated"})
        if name == "get_file_contents":
            owner, repo, path = arguments["owner"], arguments["repo"], arguments["path"].strip("/")
            payload = self._rest(
                "GET",
                f"/repos/{owner}/{repo}/contents/{path}",
                params={"ref": arguments.get("ref") or "main"},
            )
            if isinstance(payload, dict) and payload.get("encoding") == "base64":
                return {**payload, "decoded_content": base64.b64decode(payload.get("content", "")).decode("utf-8", "replace")}
            return payload
        raise GitHubConnectionError(f"{name} is unavailable while MCP is offline")

    def check(self) -> dict:
        profile = self._rest("GET", "/user")
        tools = self.tools(refresh=True)
        return {
            "github_user": profile.get("login"),
            "mode": self.mode,
            "tool_count": len(tools),
            "mcp_error": self.last_error or None,
        }

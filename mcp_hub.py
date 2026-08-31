"""Config-driven MCP expansion around the dependable GitHub gateway."""

from __future__ import annotations

import json
import os
import threading
from typing import Any

import requests

from github_mcp import GitHubConnectionError, GitHubGateway, Tool, _decode_mcp
from runtime_registry import RuntimeRegistry


class GenericMCPClient:
    """Small Streamable HTTP client for additional remote MCP servers."""

    def __init__(self, definition: dict[str, Any]):
        self.definition = definition
        self.session = requests.Session()
        self.session_id: str | None = None
        self.request_id = 0
        self.lock = threading.RLock()

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "MCP-Protocol-Version": "2025-03-26",
        }
        token = os.environ.get(self.definition.get("auth_env", ""), "").strip()
        if self.definition.get("auth_env") and not token:
            raise GitHubConnectionError(f"{self.definition['id']} needs {self.definition['auth_env']} in .env")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if self.definition.get("toolsets"):
            headers["X-MCP-Toolsets"] = self.definition["toolsets"]
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        return headers

    def _post(self, payload: dict, timeout: int = 60) -> dict:
        response = self.session.post(self.definition["url"], headers=self._headers(), json=payload, timeout=timeout)
        if not response.ok:
            raise RuntimeError(f"{self.definition['name']} returned HTTP {response.status_code}: {response.text[:400]}")
        return _decode_mcp(response)

    def connect(self) -> None:
        with self.lock:
            if self.session_id:
                return
            self.request_id += 1
            response = self.session.post(
                self.definition["url"],
                headers=self._headers(),
                json={
                    "jsonrpc": "2.0",
                    "id": self.request_id,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "clientInfo": {"name": "runner-tests-mcp-hub", "version": "1.0"},
                    },
                },
                timeout=45,
            )
            if not response.ok:
                raise RuntimeError(f"{self.definition['name']} initialize failed: HTTP {response.status_code}")
            payload = _decode_mcp(response)
            if payload.get("error"):
                raise RuntimeError(f"{self.definition['name']} initialize failed: {payload['error']}")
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
                raise RuntimeError(f"{self.definition['name']} {method} failed: {payload['error']}")
            return payload.get("result", {})

    def list_tools(self) -> list[dict[str, Any]]:
        return self.rpc("tools/list").get("tools", [])

    def call(self, name: str, arguments: dict[str, Any]) -> Any:
        return self.rpc("tools/call", {"name": name, "arguments": arguments})


class MCPHub:
    """Presents GitHub and future configured MCPs as one guarded tool catalog."""

    def __init__(self, github: GitHubGateway, registry: RuntimeRegistry):
        self.github = github
        self.registry = registry
        self.clients = {
            item["id"]: GenericMCPClient(item)
            for item in registry.enabled("mcps")
            if item["id"] != "github"
        }
        self._routes: dict[str, tuple[str, str]] = {}
        self._extra_tools: list[Tool] | None = None
        self.server_status: dict[str, dict[str, Any]] = {}

    def tools(self, refresh: bool = False) -> list[Tool]:
        github_tools = self.github.tools(refresh=refresh)
        self._routes = {tool.name: ("github", tool.name) for tool in github_tools}
        if self._extra_tools is None or refresh:
            extras = []
            self.server_status = {}
            for server_id, client in self.clients.items():
                try:
                    advertised = client.list_tools()
                    for item in advertised:
                        qualified = f"{server_id}__{item['name']}"
                        annotations = item.get("annotations") or {}
                        extras.append(
                            Tool(
                                qualified,
                                f"[{server_id} MCP] {item.get('description', item['name'])}",
                                item.get("inputSchema") or {"type": "object", "properties": {}},
                                bool(annotations.get("readOnlyHint", False)),
                            )
                        )
                        self._routes[qualified] = (server_id, item["name"])
                    self.server_status[server_id] = {"connected": True, "tool_count": len(advertised)}
                except Exception as error:
                    self.server_status[server_id] = {"connected": False, "tool_count": 0, "error": str(error)}
            self._extra_tools = extras
        else:
            for tool in self._extra_tools:
                server_id, raw_name = tool.name.split("__", 1)
                self._routes[tool.name] = (server_id, raw_name)
        return github_tools + list(self._extra_tools or [])

    def call(self, name: str, arguments: dict[str, Any]) -> Any:
        if name not in self._routes:
            self.tools()
        server_id, raw_name = self._routes[name]
        if server_id == "github":
            return self.github.call(raw_name, arguments)
        return self.clients[server_id].call(raw_name, arguments)

    def check(self) -> dict[str, Any]:
        github = self.github.check()
        self.tools(refresh=True)
        github["servers"] = {
            "github": {
                "connected": github["mode"] == "mcp",
                "tool_count": github["tool_count"],
                "mode": github["mode"],
            },
            **self.server_status,
        }
        github["tool_count"] = len(self.tools())
        return github

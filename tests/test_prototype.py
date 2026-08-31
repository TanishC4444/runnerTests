import unittest
from unittest.mock import Mock, patch

import github_mcp
from github_mcp import GitHubGateway, Tool
from prototype import PrototypeAgent


class PrototypeTests(unittest.TestCase):
    def test_tool_selection_keeps_catalog_small_and_relevant(self):
        gateway = Mock()
        gateway.tools.return_value = [
            Tool("get_me", "Get user profile", {"type": "object", "properties": {}}, True),
            Tool("get_file_contents", "Read file contents in a repository", {"type": "object", "properties": {}}, True),
            Tool("list_workflow_runs", "List workflow action runs", {"type": "object", "properties": {}}, True),
            Tool("create_issue", "Create an issue", {"type": "object", "properties": {}}, False),
        ]
        agent = PrototypeAgent(gateway, "fake")
        selected = agent.select_tools("read the README file")
        self.assertEqual(selected[0].name, "get_file_contents")
        self.assertEqual(len(selected), 1)

    def test_account_question_selects_get_me_first(self):
        gateway = Mock()
        gateway.tools.return_value = [
            Tool("actions_get", "Get an Actions resource", {"type": "object"}, True),
            Tool("get_me", "Get authenticated user", {"type": "object"}, True),
            Tool("create_repository", "Create repository", {"type": "object"}, False),
        ]
        agent = PrototypeAgent(gateway, "fake")
        self.assertEqual(agent.select_tools("What is my GitHub username?")[0].name, "get_me")

    def test_common_intents_choose_specific_tools(self):
        gateway = Mock()
        gateway.tools.return_value = [
            Tool("search_repositories", "Search repositories", {"type": "object"}, True),
            Tool("create_repository", "Create repository", {"type": "object"}, False),
            Tool("get_file_contents", "Read file contents", {"type": "object"}, True),
            Tool("actions_get", "Get workflow resource", {"type": "object"}, True),
            Tool("actions_list", "List workflow runs", {"type": "object"}, True),
            Tool("issue_read", "Read issue", {"type": "object"}, True),
            Tool("issue_write", "Create or update issue", {"type": "object"}, False),
        ]
        agent = PrototypeAgent(gateway, "fake")
        cases = {
            "create a repository named Demo": "create_repository",
            "read README.md from my repo": "get_file_contents",
            "show latest workflow runs": "actions_list",
            "create an issue": "issue_write",
        }
        for request, expected in cases.items():
            with self.subTest(request=request):
                self.assertEqual(agent.select_tools(request)[0].name, expected)

    def test_rest_fallback_is_used_when_mcp_discovery_fails(self):
        gateway = GitHubGateway("fake")
        with patch.object(gateway.mcp, "list_tools", side_effect=github_mcp.GitHubConnectionError("offline")):
            tools = gateway.tools(refresh=True)
        self.assertEqual(gateway.mode, "rest fallback")
        self.assertIn("get_me", {tool.name for tool in tools})

    def test_write_tools_are_not_marked_read_only(self):
        tool = Tool("create_issue", "Create issue", {"type": "object"}, False)
        self.assertFalse(tool.read_only)

    def test_web_and_background_intents_are_distinct_from_github(self):
        self.assertTrue(PrototypeAgent._wants_web("search the web for today's news"))
        self.assertFalse(PrototypeAgent._is_github_request("search the web for today's news"))
        self.assertTrue(PrototypeAgent._wants_background("use multiple agents in the background"))
        self.assertTrue(PrototypeAgent._is_github_request("show my latest GitHub workflow"))


if __name__ == "__main__":
    unittest.main()

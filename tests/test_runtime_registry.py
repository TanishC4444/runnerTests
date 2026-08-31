import json
import tempfile
import unittest
from pathlib import Path

from runtime_registry import RegistryError, RuntimeRegistry


class RegistryTests(unittest.TestCase):
    def test_default_registry_is_valid_and_selects_skill(self):
        registry = RuntimeRegistry(Path(__file__).resolve().parents[1] / "config")
        self.assertEqual(registry.skill_for("use coding agents to plan the implementation")["id"], "code_plan")
        self.assertEqual(registry.agent("hermes_analyst")["model"], "hermes3:3b")
        self.assertEqual(len(registry.enabled("mcps")), 1)

    def test_insecure_remote_mcp_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "mcps.json").write_text(json.dumps([
                {"id": "unsafe", "name": "Unsafe", "enabled": True, "url": "http://example.com/mcp"}
            ]))
            (directory / "skills.json").write_text("[]")
            (directory / "agents.json").write_text("[]")
            with self.assertRaises(RegistryError):
                RuntimeRegistry(directory)


if __name__ == "__main__":
    unittest.main()

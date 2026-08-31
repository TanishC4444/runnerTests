import time
import unittest
from pathlib import Path

from background_agents import BackgroundAgentManager
from runtime_registry import RuntimeRegistry


class FakeWeb:
    def research(self, objective):
        return f"web:{objective}"


class FakeHermes:
    def analyze(self, objective):
        return f"hermes:{objective}"


class FakeCloud(FakeHermes):
    def run(self, profile, objective):
        return f"{profile}:{objective}"


class BackgroundAgentTests(unittest.TestCase):
    def test_parallel_job_reaches_completed_synthesis(self):
        manager = BackgroundAgentManager(FakeWeb(), FakeHermes(), lambda packet: "combined:" + packet)
        job = manager.submit("research releases")
        deadline = time.time() + 2
        while time.time() < deadline and manager.get(job["id"])["status"] not in ("completed", "failed"):
            time.sleep(0.01)
        result = manager.get(job["id"])
        self.assertEqual(result["status"], "completed")
        self.assertIn("web:research releases", result["result"])
        self.assertIn("hermes:research releases", result["result"])
        self.assertTrue(all(step["status"] == "completed" for step in result["steps"]))

    def test_skill_selects_configured_agents(self):
        registry = RuntimeRegistry(Path(__file__).resolve().parents[1] / "config")
        manager = BackgroundAgentManager(FakeWeb(), FakeCloud(), lambda packet: packet, registry=registry)
        job = manager.submit("use coding agents to plan the implementation")
        deadline = time.time() + 2
        while time.time() < deadline and manager.get(job["id"])["status"] not in ("completed", "failed"):
            time.sleep(0.01)
        result = manager.get(job["id"])
        self.assertEqual(result["skill"], "code_plan")
        self.assertEqual([step["agent"] for step in result["steps"]], ["qwen_coder", "llama_reviewer", "qwen_synthesizer"])
        self.assertIn("qwen_coder", result["result"])


if __name__ == "__main__":
    unittest.main()

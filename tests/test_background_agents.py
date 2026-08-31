import time
import unittest

from background_agents import BackgroundAgentManager


class FakeWeb:
    def research(self, objective):
        return f"web:{objective}"


class FakeHermes:
    def analyze(self, objective):
        return f"hermes:{objective}"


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


if __name__ == "__main__":
    unittest.main()

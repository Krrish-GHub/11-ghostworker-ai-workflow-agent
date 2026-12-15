"""Tests for GhostWorker AI Workflow Agent."""

import unittest

from ml_engine import GhostWorkerAgent


class TestGhostWorker(unittest.TestCase):
    def test_learn_execute_and_detect_ui_drift(self) -> None:
        agent = GhostWorkerAgent()
        demo = [
            {"action": "type", "element_id": "name_input", "value": "Acme"},
            {"action": "type", "element_id": "amount_input", "value": "500"},
            {"action": "click", "element_id": "submit_btn", "value": ""},
        ]
        learned = agent.observe_demonstration(demo, ui_version="v1")
        self.assertEqual(learned["learned_count"], 3)

        v1_drift = agent.detect_ui_drift("v1")
        self.assertFalse(v1_drift["drifted"])

        v2_drift = agent.detect_ui_drift("v2")
        self.assertTrue(v2_drift["drifted"])
        self.assertTrue(any(f["moved"] and f["renamed"] for f in v2_drift["findings"]))

        exec_res = agent.execute_batch(
            [{"name_input": "Beta Corp", "amount_input": "1200"}],
            target_version="v2",
        )
        self.assertEqual(exec_res["status"], "COMPLETED_WITH_SELF_HEALING")
        self.assertEqual(exec_res["records_processed"], 1)


if __name__ == "__main__":
    unittest.main()

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from fastapi.testclient import TestClient
    from app.main import app
except ImportError:  # engine only install, API tests skip cleanly
    TestClient = None


@unittest.skipIf(TestClient is None, "FastAPI not installed")
class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health(self):
        body = self.client.get("/health").json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["network_calls"], 0)

    def test_demo_has_one_exact_and_one_near_leak(self):
        body = self.client.get("/api/demo").json()
        self.assertEqual(body["report"]["exact_leaks"]["count"], 1)
        self.assertEqual(body["report"]["near_leaks"]["count"], 1)
        self.assertEqual(body["report"]["personal_data"]["test_rows"], 1)

    def test_check_endpoint(self):
        text = "the ferry crossed the harbour before breakfast today"
        body = self.client.post("/api/check", json={
            "train": [{"text": text, "label": "positive"}],
            "test": [{"text": text, "label": "positive"}],
        }).json()
        self.assertEqual(body["verdict"], "leaked")

    def test_index_page_loads(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("SplitGuard AI", page.text)


if __name__ == "__main__":
    unittest.main()

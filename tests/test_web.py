"""Exercise the browser's real FastAPI routes with a controllable local worker."""

from pathlib import Path
import re
import tempfile
from threading import Event
import unittest

from fastapi.testclient import TestClient

from medlens.api import create_app
from medlens.api_service import JobService

QUESTION = "Does walking improve the fictional score?"
ACTION = {"X-MedLens-Action": "cancel"}


class Runner:
    def __init__(self):
        self.started, self.stopped, self.release = Event(), Event(), Event()
        self.outcome = "hold"
        self.calls = []

    def __call__(self, *args):
        raise AssertionError("Expected bounded execution")

    def run_with_budget(self, request, output, progress, budget, *, cancel_event):
        self.calls.append(request)
        progress("retrieval", "running")
        self.started.set()
        report = {"question": request.question, "stage": "complete", "status": "complete",
                  "retrieval": {"results": [{"pmid": "123", "title": "Fictional article", "score": .8}]},
                  "answer": {"status": "insufficient_evidence" if request.generate else "not_requested",
                             "claims": [], "limitations": []}}
        if self.outcome == "hold":
            if not cancel_event.wait(5):
                raise AssertionError("No cancellation")
            self.stopped.set()
            if not self.release.wait(5):
                raise AssertionError("No cleanup")
            report.update(status="interrupted", stage="retrieval")
        elif self.outcome == "timeout":
            report.update(status="failed", stage="retrieval", deadline_exceeded=True)
        elif self.outcome in ("network", "model"):
            report.update(status="failed", stage="pubmed-download" if self.outcome == "network" else "answer",
                          error={"type": "PubMedError" if self.outcome == "network" else "LlamaAssetError",
                                 "message": "PRIVATE"})
        return report


class WebTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.runner = Runner()
        self.service = JobService(self.root, self.runner)
        self.client = self.enterContext(TestClient(create_app(self.service), base_url="http://127.0.0.1:8000"))
        self.addCleanup(self.runner.release.set)
        self.addCleanup(self.service.cancel_active)

    def test_saved_article_is_local_scoped_and_never_exposes_storage_errors(self):
        from test_article_context import saved_search
        directory, _ = saved_search(self, self.root)
        path = "/v1/requests/" + directory.name + "/articles/"
        response = self.client.get(path + "1")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(response.json()["doi"], "10.1234/Example")
        self.assertEqual(self.client.get(path + "2").status_code, 404)
        self.assertEqual(self.client.get(path + "3").status_code, 404)
        self.assertEqual(self.client.get(path.replace(directory.name, "b" * 32) + "1").status_code, 404)
        self.assertEqual(self.client.get(path + "1", headers={"Origin": "https://example.org"}).status_code, 403)
        (directory / "run/dataset/manifest.json").write_bytes(b"PRIVATE")
        response = self.client.get(path + "1")
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["error"]["code"], "article_unavailable")
        self.assertNotIn("PRIVATE", response.text)
        self.assertNotIn(str(directory), response.text)
        self.assertEqual(self.runner.calls, [])

    def test_sources_only_never_opens_an_abstract_even_with_prepared_passages(self):
        from test_article_context import saved_search
        directory, _ = saved_search(self, self.root, generate=False)
        job = self.service.get(directory.name)
        self.assertIn("1", job["result"]["selection"]["context_pmids"])
        response = self.client.get("/v1/requests/" + directory.name + "/articles/1")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "unknown_article")
        self.assertNotIn("sections", response.json())

    def test_only_packaged_assets_are_served_without_creating_a_job(self):
        response = self.client.get("/")
        self.assertIn('lang="en"', response.text)
        self.assertEqual(re.findall(r'<option value="([0-9]+)"', response.text), ["10", "30", "100"])
        self.assertIn('value="100" selected', response.text)
        ids = re.findall(r' id="([^"]+)"', response.text)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(set(re.findall(r' aria-controls="([^"]+)"', response.text)) <= set(ids))
        self.assertIn("connect-src 'self'", response.headers["content-security-policy"])
        self.assertIn("frame-ancestors 'none'", response.headers["content-security-policy"])
        flags = self.client.get("/assets/labels.json").json()["flags"]
        self.assertEqual(flags["retracted"], "Retracted publication")
        self.assertEqual(flags["missing_abstract"], "No primary abstract")
        for asset, kind in [("app.css", "text/css"), ("mark.svg", "image/svg+xml"),
                            ("app.mjs", "text/javascript"), ("client.mjs", "text/javascript"),
                            ("explorer.mjs", "text/javascript"),
                            ("result.mjs", "text/javascript"), ("presentation.mjs", "text/javascript")]:
            body = self.client.get("/assets/" + asset)
            self.assertEqual(body.status_code, 200)
            self.assertIn(kind, body.headers["content-type"])
            self.assertEqual(body.headers["cache-control"], "no-store")
        for path in ["/assets/__init__.py", "/assets/%2e%2e%2fapi.py", "/results/job.json", "/run.json"]:
            self.assertEqual(self.client.get(path).status_code, 404)
        self.assertFalse(self.runner.calls)
        self.assertFalse(list(self.root.iterdir()))

    def test_browser_origins_and_explicit_cancel_action(self):
        for host in ("127.0.0.1:8000", "[::1]:8000", "localhost:8080"):
            headers = {"Host": host, "Origin": "http://" + host, "Sec-Fetch-Site": "same-origin"}
            self.assertEqual(self.client.post("/v1/plan", json={"question": QUESTION}, headers=headers).status_code, 200)
        for headers in ({"Origin": "null"}, {"Origin": "https://example.org"},
                        {"Sec-Fetch-Site": "cross-site"}, {"Host": "example.org", "Origin": "http://example.org"}):
            self.assertEqual(self.client.post("/v1/requests", json={"question": QUESTION},
                                              headers=headers).status_code, 403)
        self.assertEqual(self.client.post("/v1/requests/unknown/cancel").status_code, 400)
        self.assertFalse(self.runner.calls)

    def test_preview_cancel_wait_for_cleanup_and_ignore_an_old_id(self):
        query = {"question": QUESTION}
        plan = self.client.post("/v1/plan", json=query).json()
        self.assertFalse(self.runner.calls)
        first = self.client.post("/v1/requests", json=query).json()
        self.assertEqual(first["search_plan"], plan["search_plan"])
        path = first["links"]["self"]
        self.assertTrue(self.runner.started.wait(2))
        self.assertEqual(self.client.get(path).json()["stage"], "retrieval")
        self.assertEqual(self.client.post("/v1/requests/unknown/cancel", headers=ACTION).status_code, 404)
        self.assertFalse(self.runner.stopped.is_set())
        self.assertEqual(self.client.post(path + "/cancel", headers=ACTION).status_code, 202)
        self.assertTrue(self.runner.stopped.wait(2))
        self.assertEqual(self.client.get(path).json()["status"], "running")
        self.assertEqual(self.client.post("/v1/requests", json=query).status_code, 409)
        self.runner.release.set()
        self.service._future.result(timeout=3)
        terminal = self.client.get(path).json()
        self.assertEqual(terminal["status"], "interrupted")
        self.assertTrue(terminal["timing"]["cleanup_confirmed"])
        self.runner.stopped.clear()
        second = self.client.post("/v1/requests", json=query).json()
        self.assertEqual(self.client.post(path + "/cancel", headers=ACTION).status_code, 409)
        self.assertFalse(self.service._cancel_event.is_set())
        self.assertEqual(self.client.post(second["links"]["self"] + "/cancel", headers=ACTION).status_code, 202)
        self.service._future.result(timeout=3)

    def test_search_only_abstention_and_execution_failures_have_distinct_envelopes(self):
        for mode, code in (("normal", None), ("sources", None), ("network", "pubmed_error"),
                           ("model", "local_model_unavailable"), ("timeout", "search_timeout")):
            with self.subTest(mode=mode):
                self.runner.outcome = mode
                job = self.client.post("/v1/requests", json={"question": QUESTION, "generate": mode != "sources"}).json()
                self.service._future.result(timeout=3)
                response = self.client.get(job["links"]["self"])
                self.assertNotIn("PRIVATE", response.text)
                data = response.json()
                self.assertEqual(data["result"]["articles"][0]["pmid"], "123")
                self.assertEqual(data["status"], "failed" if code else "succeeded")
                if code:
                    self.assertEqual(data["error"]["code"], code)
                else:
                    status = "not_requested" if mode == "sources" else "insufficient_evidence"
                    self.assertEqual(data["result"]["answer"]["status"], status)

    def test_poll_counts_during_processing_keep_result_private_and_yield_to_final_report(self):
        counts = {"fetched_article_count": 4, "queries": [
            {"status": "complete", "returned_count": 4, "total_count": 200}, {"status": "failed"}]}

        def replay(request, output, progress):
            progress.update("passage-embeddings", "running", {**counts, "debug": "PRIVATE"})
            self.runner.started.set()
            self.runner.release.wait(5)
            return {"status": "complete", "stage": "complete", "live": {"fetched_article_count": 4},
                    "answer": {"status": "not_requested", "claims": []}}

        service = JobService(self.root / "counts", replay)
        with TestClient(create_app(service)) as client:
            response = client.post("/v1/requests", json={"question": "Top 5 habits for sleep", "generate": False})
            path = response.headers["location"]
            try:
                self.assertTrue(self.runner.started.wait(2))
                running = client.get(path).json()
                self.assertEqual(running["search_progress"], counts)
                self.assertIsNone(running["result"])
            finally:
                self.runner.release.set()
            service._future.result(timeout=3)
            terminal = client.get(path).json()
            self.assertIsNone(terminal.get("search_progress"))
            self.assertEqual(terminal["result"]["search"]["fetched_article_count"], 4)

    def test_browser_can_resolve_a_partial_answer_to_public_study_passages(self):
        import test_live_synthesis as live
        case = live.LiveSynthesisTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        question = "Top 5 habits for the fictional score"

        def replay(request, output, progress):
            return case.run_case("browser", request.question, broad=True, failed_search=True)

        service = JobService(self.root / "replay", replay)
        with TestClient(create_app(service)) as client:
            plan = client.post("/v1/plan", json={"question": question, "limit": 100}).json()
            response = client.post("/v1/requests", json={"question": question, "generate": True, "limit": 100})
            self.assertEqual(response.status_code, 202)
            self.assertEqual(response.json()["search_plan"], plan["search_plan"])
            service._future.result(timeout=5)
            saved = client.get(response.headers["location"])
            result = saved.json()["result"]
            answer = result["answer"]
            self.assertEqual(answer["warnings"][0]["code"], "incomplete_pubmed_search")
            self.assertNotIn("model_calls", answer)
            self.assertNotIn("results_by_quote_id", saved.text)
            self.assertEqual(answer["synthesis"]["status"], "partial")
            self.assertEqual(len(answer["synthesis"]["findings"]), 3)
            refs = {c["quote_id"]: c for row in answer["claims"] for c in row["citations"]}
            passages = {p["quote_id"]: (study, p) for study in result["study_evidence"]["studies"]
                        for p in study["passages"]}
            for row in [answer["synthesis"]["summary"], *answer["synthesis"]["findings"]]:
                for key in row["quote_ids"]:
                    study, passage = passages[key]
                    self.assertEqual((refs[key]["quote"], refs[key]["pmid"]),
                                     (passage["quote"], study["pmid"]))
                    self.assertEqual(refs[key]["matches"][0]["char_start"], passage["char_start"])
            self.assertIn("null_language", client.get("/assets/labels.json").json()["limits"])

"""Exercise actual POST bodies, global limits and offline replay with synthetic records."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs

from medlens.ingestion.pubmed import PubMedError
from medlens.ingestion.snapshots import SnapshotError, download_searches, load_snapshot
from medlens.parsing.dataset import build_dataset, load_dataset
from pubmed_helpers import http_error, make_client, search_json, xml_records


class BoundedSnapshotTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.snapshot = self.root / "snapshot"
        self.searches = [("primary", 2), ("reviews", 1)]

    def test_overlap_preserves_windows_fetches_once_and_replays_offline(self):
        client, _, transport = make_client([search_json(["5", "2"], 30), search_json(["2"], 10),
                                             xml_records(["2", "5"])])
        manifest = download_searches(client, self.searches, self.snapshot, limit=3)
        self.assertEqual(manifest["pmids"], ["5", "2"])
        self.assertEqual([r["pmids"] for r in manifest["searches"]], [["5", "2"], ["2"]])
        self.assertIsNone(manifest["total_count"])
        params = [parse_qs(request.data.decode()) for _, request, _ in transport.calls]
        self.assertEqual([row["retmax"] for row in params[:2]], [["2"], ["1"]])
        self.assertEqual(params[2]["id"], ["5,2"])
        self.assertEqual(len(params), 3)
        with patch("socket.socket", side_effect=AssertionError("offline")):
            self.assertEqual(load_snapshot(self.snapshot).manifest, manifest)
            build_dataset(self.snapshot, self.root / "dataset")
            self.assertEqual(load_dataset(self.root / "dataset").manifest["pmids"], ["5", "2"])

    def test_second_search_and_combined_order_must_match_raw_bytes(self):
        client, _, _ = make_client([search_json(["5", "2"], 3), search_json(["7"], 10),
                                    xml_records(["5", "2", "7"])])
        manifest = download_searches(client, self.searches, self.snapshot, limit=3)
        path = self.snapshot / "manifest.json"
        for mutate in (lambda m: m["pmids"].reverse(),
                       lambda m: m["searches"][1].update(pmids=["5"]),
                       lambda m: m["searches"][1].update(query="changed"),
                       lambda m: m["responses"][1]["parameters"].update(retmax="3"),
                       lambda m: m.update(total_count=13)):
            changed = json.loads(json.dumps(manifest))
            mutate(changed)
            path.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaises(SnapshotError):
                load_snapshot(self.snapshot)
        path.write_text(json.dumps(manifest), encoding="utf-8")
        (self.snapshot / "search-0002.json").write_bytes(b"changed")
        with self.assertRaisesRegex(SnapshotError, "checksum"):
            load_snapshot(self.snapshot)

    def test_duplicate_or_over_budget_searches_do_not_send_requests(self):
        client, _, transport = make_client([])
        for searches in ([], [("A", 2), (" a ", 1)], [("a", 3), ("b", 1)],
                         [("a", 1), ("b", 1), ("c", 1)], [("a", 2), ("b", True)]):
            with self.assertRaises(ValueError):
                download_searches(client, searches, self.snapshot, limit=3)
        self.assertFalse(self.snapshot.exists())
        self.assertEqual(transport.calls, [])

    def test_failure_after_first_search_never_becomes_an_empty_complete_result(self):
        client, _, transport = make_client([search_json(["5", "2"], 2), http_error(400)])
        with self.assertRaises(PubMedError):
            download_searches(client, self.searches, self.snapshot, limit=3)
        self.assertEqual(len(transport.calls), 2)
        manifest = json.loads((self.snapshot / "manifest.json").read_bytes())
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["searches"][0]["pmids"], ["5", "2"])
        with self.assertRaises(SnapshotError):
            load_snapshot(self.snapshot)

    def test_one_deadline_covers_retry_rate_limit_and_fetch(self):
        client, clock, transport = make_client([http_error(503), search_json(["2"], 1), search_json([], 0)])
        with client.request_window(seconds=1.6, max_attempts=6):
            with self.assertRaisesRegex(PubMedError, "shared time"):
                download_searches(client, self.searches, self.snapshot, limit=3)
        self.assertEqual(len(transport.calls), 3)
        self.assertAlmostEqual(clock.now(), 1.4)
        for actual, expected in zip(transport.calls, [1.6, .6, .2]):
            self.assertAlmostEqual(actual[2], expected)

    def test_hard_attempt_cap_counts_retries_across_queries(self):
        client, clock, transport = make_client([http_error(503), search_json([], 0)])
        with client.request_window(seconds=20, max_attempts=2):
            with self.assertRaisesRegex(PubMedError, "attempt limit"):
                download_searches(client, self.searches, self.snapshot, limit=3)
        self.assertEqual(len(transport.calls), 2)
        self.assertEqual(clock.sleeps, [1.0])

    def test_long_retry_after_does_not_consume_the_remaining_budget(self):
        client, clock, transport = make_client([http_error(429, "30")])
        with client.request_window(seconds=10, max_attempts=6):
            with self.assertRaisesRegex(PubMedError, "shared time"):
                client.search("topic")
        self.assertEqual(clock.sleeps, [])
        self.assertEqual(len(transport.calls), 1)

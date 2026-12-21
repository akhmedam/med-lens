"""Exercise pin enforcement, interrupted transfers and Windows assembly offline."""

import hashlib
from http.client import IncompleteRead
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("windows_setup", ROOT / "scripts/prepare_windows_runtime.py")
setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup)


def digest(body):
    return hashlib.sha256(body).hexdigest()


class SetupTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "file"

    def test_hash_lock_covers_application_requirements(self):
        pins = set()
        for line in (ROOT / "requirements-windows-x64.lock").read_text().splitlines():
            if line and not line.startswith("#"):
                self.assertRegex(line, r"^[\w.-]+==[\w.]+ --hash=sha256:[0-9a-f]{64}$")
                pin = line.split()[0]
                self.assertNotIn(pin, pins)
                pins.add(pin)
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())
        self.assertFalse(set(project["project"]["dependencies"]) - pins)
        self.assertIn("setuptools==83.0.0", pins)

    def test_offline_missing_then_verified_download_then_reuse(self):
        with patch.object(setup, "urlopen", return_value=io.BytesIO(b"ok")) as opener:
            args = self.path, 2, digest(b"ok"), "https://example.invalid"
            with self.assertRaises(FileNotFoundError):
                setup.obtain(*args, False)
            opener.assert_not_called()
            setup.obtain(*args, True)
            setup.obtain(*args, False)
            setup.obtain(*args, True)
            opener.assert_called_once()
            self.assertEqual(self.path.read_bytes(), b"ok")

    def test_short_long_wrong_or_interrupted_stream_never_publishes(self):
        for body in (b"x", b"xyz", b"xx"):
            with self.assertRaises(ValueError):
                setup.publish_stream(self.path, io.BytesIO(body), 2, digest(b"ok"))
            self.assertEqual(list(self.root.iterdir()), [])
        class Broken:
            def read(self, size):
                raise ConnectionResetError()
        with self.assertRaises(ConnectionResetError):
            setup.publish_stream(self.path, Broken(), 2, digest(b"ok"))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_conflict_requires_manual_recovery(self):
        self.path.write_bytes(b"xx")
        with patch.object(setup, "urlopen") as opener, self.assertRaisesRegex(ValueError, "Conflicting"):
            setup.obtain(self.path, 2, digest(b"ok"), "https://example.invalid", True)
        opener.assert_not_called()
        self.assertEqual(self.path.read_bytes(), b"xx")

    def test_interrupted_http_body_suggests_retry_without_echoing_url(self):
        with patch.object(setup, "urlopen", side_effect=IncompleteRead(b"partial")):
            with self.assertRaisesRegex(OSError, "Retry with --download") as error:
                setup.obtain(self.path, 2, digest(b"ok"), "https://example.invalid", True)
        self.assertNotIn("example.invalid", str(error.exception))
        self.assertFalse(self.path.exists())

    def test_upstream_bge_config_normalizes_to_original_pin(self):
        config = {"clean_up_tokenization_spaces": True, "cls_token": "[CLS]", "do_basic_tokenize": True,
                  "do_lower_case": True, "mask_token": "[MASK]", "model_max_length": 512, "never_split": None,
                  "pad_token": "[PAD]", "sep_token": "[SEP]", "strip_accents": None,
                  "tokenize_chinese_chars": True, "tokenizer_class": "BertTokenizer", "unk_token": "[UNK]"}
        raw = (json.dumps(config, indent=2) + "\n").encode()
        spec = json.loads((ROOT / "configs/model-assets.json").read_bytes())["models"]["bge_tokenizer"]
        name = "tokenizer_config.json"
        files = {name: spec["files"][name]}
        source = {"model_id": spec["repo_id"], "revision": spec["revision"]}
        with patch.object(setup, "urlopen", return_value=io.BytesIO(raw)):
            setup.prepare_files(self.root, "fixture", source, files, "manifest.json", True)
        self.assertEqual(setup.sha_file(self.root / "fixture" / name), files[name]["sha256"])

    def test_archive_rechecks_installed_dll_and_rejects_mixed_builds(self):
        with ZipFile(self.path, "w") as archive:
            archive.writestr("llama-server.exe", b"server")
            archive.writestr("ggml.dll", b"one")
        directory = setup.folder(self.root, "local/vulkan")
        with patch.object(setup, "SERVER_SHA256", digest(b"server")):
            setup.unpack(self.path, directory)
            (directory / "ggml.dll").write_bytes(b"two")
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                setup.unpack(self.path, directory)
            (directory / "ggml.dll").write_bytes(b"one")
            (directory / "old.dll").write_bytes(b"old")
            with self.assertRaisesRegex(ValueError, "Unexpected binary"):
                setup.unpack(self.path, directory)

    def test_archive_names_and_linked_parents_cannot_escape(self):
        with ZipFile(self.path, "w") as archive:
            archive.writestr("llama-server.exe", b"server")
            archive.writestr("../escaped.dll", b"x")
        with self.assertRaisesRegex(ValueError, "layout"):
            setup.unpack(self.path, setup.folder(self.root, "local"))
        self.assertFalse((self.root / "escaped.dll").exists())
        with patch.object(setup, "is_link", return_value=True), self.assertRaisesRegex(ValueError, "linked"):
            setup.folder(self.root, ".cache/models")
        self.assertFalse((self.root / ".cache").exists())

"""Memory reporting keeps the existing byte contract across operating systems."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from medlens.inference.memory import peak_rss_bytes


class PeakMemoryTests(unittest.TestCase):
    def test_native_counter_is_positive_and_monotonic(self):
        before = peak_rss_bytes()
        self.assertIsInstance(before, int)
        self.assertGreater(before, 0)
        self.assertGreaterEqual(peak_rss_bytes(), before)

    def test_windows_uses_peak_working_set_without_resource(self):
        process = SimpleNamespace(memory_info=lambda: SimpleNamespace(peak_wset=654321, rss=1))
        with patch.object(sys, "platform", "win32"), patch.dict(sys.modules, {
                "resource": None, "psutil": SimpleNamespace(Process=lambda: process)}):
            self.assertEqual(peak_rss_bytes(), 654321)

    def test_posix_units_do_not_depend_on_psutil(self):
        usage = SimpleNamespace(RUSAGE_SELF=0, getrusage=lambda _: SimpleNamespace(ru_maxrss=123))
        with patch.dict(sys.modules, {"resource": usage, "psutil": None}):
            for platform, expected in (("darwin", 123), ("linux", 123 * 1024)):
                with self.subTest(platform=platform), patch.object(sys, "platform", platform):
                    self.assertEqual(peak_rss_bytes(), expected)

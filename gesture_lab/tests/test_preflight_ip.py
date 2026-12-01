"""Live startup preflight must fail closed when the local address is absent."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import preflight


class MockBridge:
    def __init__(self, executable, *, mode):
        if mode != "mock":
            raise AssertionError("Preflight must never initialize live transport")
        self.alive = True

    def start(self):
        return {"mode": "mock", "transport_initialized": False,
                "blocked_network_or_dds_attempts": []}

    def close(self):
        self.alive = False

    def snapshot(self):
        return {"alive": self.alive}


class RequiredLocalIPTests(unittest.TestCase):
    def run_check(self, flags, local_ip):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            with patch("sys.argv", ["preflight.py", "--output", str(output), *flags]), \
                    patch.object(preflight, "inspect_assets", return_value=[{"passed": True}]), \
                    patch.object(preflight, "BridgeClient", MockBridge), \
                    patch.object(preflight, "local_interfaces", return_value=local_ip) as read_ip, \
                    contextlib.redirect_stdout(io.StringIO()):
                code = preflight.main()
            report = json.loads(output.read_text(encoding="utf-8"))
        self.assertTrue(report["worker_closed"])
        self.assertFalse(report["robot_commands_sent"])
        return code, report, read_ip.call_count

    def test_required_address_passes_when_verified_without_check_flag(self):
        code, report, calls = self.run_check(["--require-local-ip"], {"checked": True, "configured": True})
        self.assertEqual(code, 0)
        self.assertTrue(report["passed"])
        self.assertTrue(report["local_ip_required"])
        self.assertEqual(calls, 1)

    def test_missing_or_unverifiable_required_address_blocks_live_startup(self):
        for result in ({"checked": True, "configured": False},
                       {"checked": False, "reason": "Local adapter query failed"},
                       {"checked": False, "configured": True}):
            with self.subTest(result=result):
                code, report, calls = self.run_check(["--require-local-ip"], result)
                self.assertEqual(code, 1)
                self.assertFalse(report["passed"])
                self.assertIn("live startup is blocked", report["error"])
                self.assertEqual(calls, 1)

    def test_report_only_mode_keeps_existing_offline_pass_semantics(self):
        code, report, calls = self.run_check(["--check-local-ip"], {"checked": True, "configured": False})
        self.assertEqual(code, 0)
        self.assertTrue(report["passed"])
        self.assertFalse(report["local_ip_required"])
        self.assertFalse(report["local_ip"]["configured"])
        self.assertEqual(calls, 1)

    def test_default_offline_check_does_not_query_local_configuration(self):
        code, report, calls = self.run_check([], None)
        self.assertEqual(code, 0)
        self.assertNotIn("local_ip", report)
        self.assertEqual(calls, 0)


if __name__ == "__main__":
    unittest.main()

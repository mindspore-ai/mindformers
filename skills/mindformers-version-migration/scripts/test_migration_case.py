"""Gate regression tests. All fixtures are artificial, never model evidence."""
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import migration_case as migration


class MigrationCaseTests(unittest.TestCase):
    """Validate tool behavior with isolated, artificial fixtures."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.case = migration.new_case("test-only-model", "1" * 40, "2" * 40,
                                       "resume", distributed=True)
        self.case["scope_confirmed"] = True
        log = self.root / "test-only.log"
        log.write_text("ARTIFICIAL UNIT TEST FIXTURE, NOT MODEL MEASUREMENTS\n", encoding="utf-8")
        for name, gate in self.case["gates"].items():
            gate.update({"status": "pass", "evidence": [{"path": log.name, "sha256": migration.digest(log),
                                       "kind": "measured"}]})
            if name in {"precision", "performance", "resume"}:
                gate["metrics"] = [{"name": "test_error", "value": 0.0, "op": "<=",
                                    "limit": 0.01, "unit": "absolute"}]


    def check(self):
        return migration.check_case(self.case, self.root)

    def test_complete_record_is_accepted(self):
        self.assertEqual(self.check()["state"], "ACCEPTED")

    def test_new_record_cannot_pass(self):
        self.case = migration.new_case("model", "1" * 40, "2" * 40, "inference")
        self.assertEqual(self.check()["state"], "INCOMPLETE")

    def test_unconfirmed_scope_cannot_pass(self):
        self.case["scope_confirmed"] = False
        self.assertIn("scope", self.check()["technical_issues"])
        self.assertEqual(self.check()["state"], "INCOMPLETE")

    def test_blocked_gate_evidence_is_still_checked(self):
        self.case["gates"]["load"]["status"] = "blocked"
        (self.root / "test-only.log").write_text("changed static evidence", encoding="utf-8")
        issues = self.check()["technical_issues"]["load"]
        self.assertTrue(any("hash mismatch" in issue for issue in issues))

    def test_missing_required_gate_cannot_pass(self):
        for name in ("load", "precision", "resume", "distributed", "rollback"):
            with self.subTest(gate=name):
                gate = self.case["gates"].pop(name)
                self.assertEqual(self.check()["state"], "INCOMPLETE")
                self.case["gates"][name] = gate

    def test_failed_or_pending_gate_cannot_pass(self):
        for status in ("pending", "blocked", "fail"):
            with self.subTest(status=status):
                self.case["gates"]["load"]["status"] = status
                self.assertEqual(self.check()["state"], "INCOMPLETE")

    def test_tampered_missing_or_empty_evidence_cannot_pass(self):
        path = self.root / "test-only.log"
        for content in ("tampered", "", None):
            with self.subTest(content=content):
                if content is None:
                    path.unlink()
                else:
                    path.write_text(content, encoding="utf-8")
                self.assertEqual(self.check()["state"], "INCOMPLETE")

    def test_pass_flag_without_evidence_cannot_pass(self):
        self.case["gates"]["load"]["evidence"] = []
        self.assertEqual(self.check()["state"], "INCOMPLETE")

    def test_dry_run_and_synthetic_cannot_pass(self):
        for kind in ("dry_run", "synthetic", "unknown"):
            with self.subTest(kind=kind):
                self.case["gates"]["load"]["evidence"][0]["kind"] = kind
                self.assertEqual(self.check()["state"], "INCOMPLETE")

    def test_failed_threshold_and_boundary(self):
        metric = self.case["gates"]["precision"]["metrics"][0]
        metric["value"] = 0.02
        self.assertEqual(self.check()["state"], "INCOMPLETE")
        metric["value"] = 0.01
        self.assertEqual(self.check()["state"], "ACCEPTED")
        metric.update({"op": ">=", "limit": 1.0, "value": 0.9})
        self.assertEqual(self.check()["state"], "INCOMPLETE")

    def test_nonfinite_boolean_and_string_metrics_cannot_pass(self):
        metric = self.case["gates"]["precision"]["metrics"][0]
        for value in (float("nan"), float("inf"), float("-inf"), True, "0"):
            with self.subTest(value=value):
                metric["value"] = value
                self.assertEqual(self.check()["state"], "INCOMPLETE")

    def test_numeric_gate_requires_metrics(self):
        self.case["gates"]["resume"]["metrics"] = []
        self.assertEqual(self.check()["state"], "INCOMPLETE")

    def test_unexpected_gate_is_rejected(self):
        self.case["gates"]["unrelated"] = {"status": "pass"}
        with self.assertRaises(ValueError):
            self.check()

    def test_old_schema_is_rejected(self):
        self.case["schema_version"] = 1
        with self.assertRaises(ValueError):
            self.check()

    def test_unpinned_revision_cannot_pass(self):
        self.case["source_revision"] = "main"
        self.assertEqual(self.check()["state"], "INCOMPLETE")

    def test_scope_cannot_hide_parallel_requirement(self):
        self.case["scope"]["distributed"] = False
        self.case["scope"]["topology_changed"] = True
        del self.case["gates"]["distributed"]
        self.assertEqual(self.check()["state"], "INCOMPLETE")

    def test_evidence_cannot_escape_case_directory(self):
        """Reject absolute paths, parent traversal and escaping symbolic links."""
        with tempfile.TemporaryDirectory() as external:
            outside = Path(external) / "outside.log"
            outside.write_text("outside", encoding="utf-8")
            (self.root / "link.log").symlink_to(outside)
            evidence = self.case["gates"]["load"]["evidence"][0]
            for path in (str(outside), "../outside.log", "link.log"):
                with self.subTest(path=path):
                    evidence["path"] = path
                    evidence["sha256"] = migration.digest(outside)
                    self.assertEqual(self.check()["state"], "INCOMPLETE")

    def test_invalid_schema_and_scope_raise(self):
        original = copy.deepcopy(self.case)
        for key, value in (("schema_version", True), ("schema_version", 2.0), ("schema_version", "2"),
                           ("scope", {}), ("gates", [])):
            with self.subTest(key=key):
                self.case = copy.deepcopy(original)
                self.case[key] = value
                with self.assertRaises(ValueError):
                    self.check()

    def test_cli_lifecycle_and_no_overwrite(self):
        """Exercise the CLI and preserve existing cases on repeated initialization."""
        script = Path(migration.__file__).resolve()
        out = self.root / "created"
        command = [sys.executable, str(script), "init", "--out", str(out),
                   "--model", "test-only", "--source", "1" * 40,
                   "--target", "2" * 40, "--workload", "inference"]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        before = (out / "case.json").read_bytes()
        self.assertTrue((out / "record.md").is_file())
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertEqual((out / "case.json").read_bytes(), before)
        result = subprocess.run([sys.executable, str(script), "check", str(out / "case.json")],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)["state"], "INCOMPLETE")
        (out / "case.json").write_text("broken JSON", encoding="utf-8")
        result = subprocess.run([sys.executable, str(script), "check", str(out / "case.json")],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

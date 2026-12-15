"""Unit tests for the unified evals.repair_benchmark package."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evals.repair_benchmark import metrics, publisher, runner, schema


class SchemaTests(unittest.TestCase):
    def test_repo_root_points_to_repository_root(self) -> None:
        self.assertTrue((schema.REPO_ROOT / "Cargo.toml").exists())
        self.assertEqual(
            schema.REPO_ROOT / "evals" / "repair_benchmark",
            Path(__file__).resolve().parent,
        )

    def test_write_text_normalizes_bytes_and_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bytes_path = root / "nested" / "bytes.log"
            none_path = root / "nested" / "none.log"
            schema.write_text(bytes_path, b"hello \xff world")
            schema.write_text(none_path, None)
            self.assertEqual(bytes_path.read_text(encoding="utf-8"), "hello \ufffd world")
            self.assertEqual(none_path.read_text(encoding="utf-8"), "")


class MetricsTests(unittest.TestCase):
    def test_bucket_metrics_uses_safe_key_lookups(self) -> None:
        bucket = metrics.bucket_metrics(
            [
                {"outcome": "verified_repair", "verified_repair": True, "accepted_patch": True},
                {"outcome": "no_patch"},
            ]
        )
        self.assertEqual(bucket["attempted_cases"], 2)
        self.assertEqual(bucket["verified_repairs"], 1)
        self.assertEqual(bucket["accepted_patches"], 1)
        self.assertEqual(bucket["false_greens"], 0)
        self.assertEqual(bucket["verified_repair_rate"], 0.5)
        self.assertEqual(bucket["accepted_patch_rate"], 0.5)
        self.assertEqual(bucket["false_green_rate"], 0.0)
        self.assertEqual(
            bucket["repair_outcome_distribution"],
            {"no_patch": 1, "verified_repair": 1},
        )

    def test_derive_tier_accepts_str_and_path_manifest_path(self) -> None:
        case = {"id": "custom_case"}
        self.assertEqual(
            metrics.derive_tier(case, manifest_path="evals/v0/tier2-manifest.json"),
            "tier2",
        )
        self.assertEqual(
            metrics.derive_tier(case, manifest_path=Path("evals/v0/tier1-manifest.json")),
            "tier1",
        )

    def test_compute_report_breakdowns_returns_all_canonical_keys(self) -> None:
        results = [
            metrics.normalized_case_result(
                {
                    "difficulty": "easy",
                    "tier": "tier1",
                    "verifier_class": "cargo_test",
                    "outcome": "verified_repair",
                    "verified_repair": True,
                    "accepted_patch": True,
                    "false_green": False,
                    "apply_edit_attempts": 2,
                    "apply_edit_accepted_steps": 1,
                    "generation_failures": 1,
                }
            )
        ]
        breakdowns = metrics.compute_report_breakdowns(results)
        self.assertEqual(
            set(breakdowns.keys()),
            {
                "repair_outcome_distribution",
                "difficulty_breakdown",
                "tier_breakdown",
                "verifier_class_breakdown",
                "candidate_lineage_breakdown",
                "candidate_attempt_breakdown",
                "failure_attribution",
                "execution_diagnostics",
            },
        )
        self.assertEqual(breakdowns["repair_outcome_distribution"], {"verified_repair": 1})
        self.assertEqual(breakdowns["execution_diagnostics"]["generation_failures"], 1)
        self.assertEqual(
            breakdowns["candidate_attempt_breakdown"]["apply_edit"],
            {"attempts": 2, "accepted_steps": 1},
        )
        self.assertEqual(breakdowns["failure_attribution"], {})


class CliParityTests(unittest.TestCase):
    def test_run_list_json_parity(self) -> None:
        module_proc = subprocess.run(
            [sys.executable, "-m", "evals.repair_benchmark", "run", "--list-json", "--limit", "2"],
            cwd=str(schema.REPO_ROOT),
            text=True,
            capture_output=True,
            check=False,
        )
        script_proc = subprocess.run(
            [sys.executable, "evals/repair_benchmark/run.py", "--list-json", "--limit", "2"],
            cwd=str(schema.REPO_ROOT),
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(module_proc.returncode, 0, module_proc.stderr)
        self.assertEqual(script_proc.returncode, 0, script_proc.stderr)
        self.assertEqual(module_proc.stdout, script_proc.stdout)
        parsed = json.loads(module_proc.stdout)
        self.assertEqual(len(parsed), 2)

    def test_run_script_works_outside_repo_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(schema.REPO_ROOT / "evals" / "repair_benchmark" / "run.py"),
                    "--list-json",
                    "--limit",
                    "2",
                ],
                cwd=tmp,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(len(json.loads(proc.stdout)), 2)

    def test_publish_pending_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mod_out = Path(tmp) / "module"
            script_out = Path(tmp) / "script"
            module_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "evals.repair_benchmark",
                    "publish",
                    "--pending",
                    "--output-dir",
                    str(mod_out),
                ],
                cwd=str(schema.REPO_ROOT),
                text=True,
                capture_output=True,
                check=False,
            )
            script_proc = subprocess.run(
                [
                    sys.executable,
                    "evals/repair_benchmark/publish.py",
                    "--pending",
                    "--output-dir",
                    str(script_out),
                ],
                cwd=str(schema.REPO_ROOT),
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(module_proc.returncode, 0, module_proc.stderr)
            self.assertEqual(script_proc.returncode, 0, script_proc.stderr)
            mod_md = (mod_out / publisher.TRACK_MARKDOWN).read_text(encoding="utf-8")
            script_md = (script_out / publisher.TRACK_MARKDOWN).read_text(encoding="utf-8")
            self.assertEqual(mod_md, script_md)

    def test_publish_value_error_exits_with_code_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_report = Path(tmp) / "bad.json"
            schema.write_json(bad_report, {"schema_version": "wrong", "mode": "quality"})
            for cmd in (
                [
                    sys.executable,
                    "-m",
                    "evals.repair_benchmark",
                    "publish",
                    "--quality-report",
                    str(bad_report),
                    "--agent-sweep-report",
                    str(bad_report),
                    "--output-dir",
                    tmp,
                ],
                [
                    sys.executable,
                    "evals/repair_benchmark/publish.py",
                    "--quality-report",
                    str(bad_report),
                    "--agent-sweep-report",
                    str(bad_report),
                    "--output-dir",
                    tmp,
                ],
            ):
                proc = subprocess.run(
                    cmd,
                    cwd=str(schema.REPO_ROOT),
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertIn("must declare", proc.stderr)


if __name__ == "__main__":
    unittest.main()

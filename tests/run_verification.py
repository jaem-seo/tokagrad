#!/usr/bin/env python3
"""Run numerical verification in isolated processes; skipped checks fail by default.

    python tests/run_verification.py
    python tests/run_verification.py --suites conservation gradients

The full configured ITER duration is used. Inputs and physics are never edited.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("grid_convergence", "timestep_convergence", "conservation", "gradients", "surrogates")


class ReportingResult(unittest.TextTestResult):
    def startTest(self, test):
        super().startTest(test)
        self._start = time.perf_counter()

    def stopTest(self, test):
        self.timings[test.id()] = time.perf_counter() - self._start
        super().stopTest(test)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.timings = {}


def worker(suite, output):
    module = importlib.import_module(f"test_{suite}")
    tests = unittest.defaultTestLoader.loadTestsFromModule(module)
    result = unittest.TextTestRunner(verbosity=2, resultclass=ReportingResult).run(tests)
    report = {"suite": suite, "tests_run": result.testsRun,
              "failures": [{"test": t.id(), "traceback": msg} for t, msg in result.failures],
              "errors": [{"test": t.id(), "traceback": msg} for t, msg in result.errors],
              "skipped": [{"test": t.id(), "reason": msg} for t, msg in result.skipped],
              "seconds_by_test": result.timings,
              "successful": result.wasSuccessful() and result.testsRun > 0 and not result.skipped}
    (output / f"suite_{suite}.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["successful"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", type=Path, default=ROOT / "inputs/benchmark.json")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--suites", choices=SUITES, nargs="+", default=list(SUITES))
    parser.add_argument("--fann-source", type=Path, help="Unpacked official FANN 2.2.0 source")
    parser.add_argument("--worker", choices=SUITES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    stamp = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")
    output = (args.output_dir or ROOT / "outputs/verification" / stamp).resolve()
    if not args.worker and output.exists() and any(output.iterdir()):
        parser.error("Choose a new/empty --output-dir; old reports are preserved to avoid mixing runs")
    output.mkdir(parents=True, exist_ok=True)
    os.environ["TOKAGRAD_TEST_INPUT"] = str(args.input_file.resolve())
    os.environ["TOKAGRAD_TEST_OUTPUT"] = str(output)
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/tokagrad_mpl_cache")
    if args.fann_source:
        os.environ["FANN_SOURCE"] = str(args.fann_source.resolve())
    if args.worker:
        return worker(args.worker, output)
    paths = [args.input_file.resolve(), *sorted((ROOT / "src/tokagrad").glob("*.py"))]
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    before = {str(p): sha(p) for p in paths}
    test_paths = sorted((ROOT / "tests").glob("*.py"))
    tests_before = {str(p.relative_to(ROOT)): sha(p) for p in test_paths}
    summary = {"input_file": str(args.input_file.resolve()), "started_at_Asia_Seoul": stamp,
               "file_sha256_before": before, "test_code_sha256_before": tests_before,
               "suites": [], "status": "running"}
    target = output / "summary.json"
    for suite in args.suites:
        print(f"\nRunning {suite} verification ...", flush=True)
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", suite,
                   "--input-file", str(args.input_file.resolve()), "--output-dir", str(output)]
        start = time.perf_counter()
        completed = subprocess.run(command, cwd=ROOT)
        report_path = output / f"suite_{suite}.json"
        report = json.loads(report_path.read_text()) if report_path.exists() else {
            "suite": suite, "successful": False, "error": "Worker exited without report"}
        report.update(exit_code=completed.returncode, wall_time_seconds=time.perf_counter() - start)
        summary["suites"].append(report)
        target.write_text(json.dumps(summary, indent=2) + "\n")
    summary["input_and_physics_unchanged"] = all(sha(Path(p)) == digest for p, digest in before.items())
    summary["test_code_sha256"] = {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / "tests").glob("*.py"))}
    summary["test_code_unchanged"] = summary["test_code_sha256"] == tests_before
    passed = summary["input_and_physics_unchanged"] and summary["test_code_unchanged"] and all(
        s["successful"] and s["exit_code"] == 0 for s in summary["suites"])
    summary["status"] = "passed" if passed else "failed"
    target.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nVerification {summary['status'].upper()}: {target}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

# Runs a generated test file --repeats times on the buggy and on the fixed
# checkout. A test counts only if all runs on a side agree; otherwise it is flaky.
#
# Per test:
#   bug_found     fails on buggy, passes on fixed
#   missed        passes on both
#   broken_test   fails on fixed
#   inconclusive  skipped or missing on a side
#   flaky         outcome changes between runs
#
# File verdict: `verdict` is the worst test verdict (strict detection);
# `verdict_green` only looks at the green tests, those that pass on fixed in
# every run (green detection). Coverage and mutation later run on the green tests.

import argparse
import shlex
import sys
from pathlib import Path
from typing import List, Optional, Set

from pytest_junit import (
    MISSING_OUTCOME,
    check_test_file_compiles,
    junit_to_pytest_node_id,
    parse_junit_outcomes,
    run_pytest_junit,
)
from results_io import write_result_json

UNCOLLECTABLE = {"collection_error", "no_tests_collected"}
_ABSENT = {"outcomes": [], "stable": False, "outcome": None, "message": None, "text": None}


def classify_bug_detection(buggy_outcome: str, fixed_outcome: str) -> str:
    if buggy_outcome in UNCOLLECTABLE or fixed_outcome in UNCOLLECTABLE:
        return "uncollectable"
    if fixed_outcome in ("failed", "error"):
        return "broken_test"
    if fixed_outcome != "passed" or buggy_outcome in ("skipped", "missing"):
        return "inconclusive"
    if buggy_outcome in ("failed", "error"):
        return "bug_found"
    return "missed"


def run_side_repeated(cwd: Path, test_args: str, work_dir: Path, prefix: str, repeats: int, timeout: float = 1800) -> List[dict]:
    runs = []
    for i in range(repeats):
        junit = work_dir / f"{prefix}_run_{i}.xml"
        exit_code, output = run_pytest_junit(cwd, test_args, junit, timeout=timeout)
        (work_dir / f"{prefix}_run_{i}.txt").write_text(output, encoding="utf-8")
        runs.append(parse_junit_outcomes(junit, exit_code, output))
    return runs


def summarize_side(runs: List[dict]) -> dict:
    """Per-test outcomes over the runs of one checkout. A test missing from a
    run counts as "missing" there, which makes it unstable."""
    n = len(runs)
    collect_fail_runs = [run for run in runs if "<collection>" in run]
    real_nodes: Set[str] = set()
    for run in runs:
        real_nodes.update(k for k in run if k != "<collection>")

    if len(collect_fail_runs) == n:
        return {"collection": collect_fail_runs[0]["<collection>"]["outcome"], "tests": {}}
    if collect_fail_runs:
        return {"collection": "flaky_collection", "tests": {}}

    tests = {}
    for node in sorted(real_nodes):
        per_run = [run.get(node, MISSING_OUTCOME) for run in runs]
        outcomes = [r["outcome"] for r in per_run]
        stable = len(set(outcomes)) == 1
        tests[node] = {
            "outcomes": outcomes,
            "stable": stable,
            "outcome": outcomes[0] if stable else None,
            "message": next((r["message"] for r in per_run if r["message"]), None),
            "text": next((r["text"] for r in per_run if r["text"]), None),
        }
    return {"collection": "ok", "tests": tests}


def _degenerate(verdict: str, repeats: int, **extra) -> dict:
    return {
        "verdict": verdict, "verdict_green": "no_green_tests", "repeats": repeats,
        "n_tests": 0, "n_flaky": 0, "n_green": 0, "n_broken": 0,
        "buggy_passed": 0, "buggy_total": 0, "fixed_passed": 0, "fixed_total": 0,
        "green_fixed_junit_nodes": [], "green_fixed_pytest_args": None,
        "per_test": {}, **extra,
    }


def compute_reliability(buggy_runs: List[dict], fixed_runs: List[dict]) -> dict:
    repeats = len(fixed_runs)
    b = summarize_side(buggy_runs)
    f = summarize_side(fixed_runs)

    if b["collection"] in UNCOLLECTABLE or f["collection"] in UNCOLLECTABLE:
        return _degenerate("uncollectable", repeats,
                           buggy_collection_status=b["collection"], fixed_collection_status=f["collection"])
    if "flaky_collection" in (b["collection"], f["collection"]):
        return _degenerate("flaky", repeats, flaky_reason="collection",
                           buggy_collection_status=b["collection"], fixed_collection_status=f["collection"])

    per_test = {}
    for node in sorted(set(b["tests"]) | set(f["tests"])):
        bt = b["tests"].get(node, _ABSENT)
        ft = f["tests"].get(node, _ABSENT)
        usable = bt["stable"] and ft["stable"]
        verdict = classify_bug_detection(bt["outcome"], ft["outcome"]) if usable else "flaky"
        per_test[node] = {
            "buggy": bt["outcome"], "buggy_stable": bt["stable"], "buggy_outcomes": bt["outcomes"],
            "fixed": ft["outcome"], "fixed_stable": ft["stable"], "fixed_outcomes": ft["outcomes"],
            "verdict": verdict,
            "buggy_message": bt["message"], "buggy_text": bt["text"],
            "fixed_message": ft["message"], "fixed_text": ft["text"],
        }

    # green: passes on fixed in every run (buggy side may be unstable)
    green_nodes = sorted(n for n, v in per_test.items() if v["fixed_stable"] and v["fixed"] == "passed")
    green_verdicts = {per_test[n]["verdict"] for n in green_nodes}
    for verdict_green in ("bug_found", "flaky", "inconclusive", "missed"):
        if verdict_green in green_verdicts:
            break
    else:
        verdict_green = "no_green_tests"

    # strict verdict: the worst test verdict
    verdicts = {v["verdict"] for v in per_test.values()}
    for overall in ("broken_test", "bug_found", "flaky", "inconclusive", "missed"):
        if overall in verdicts:
            break
    else:
        overall = "no_green_tests"

    return {
        "verdict": overall,
        "verdict_green": verdict_green,
        "repeats": repeats,
        "n_tests": len(per_test),
        "n_flaky": sum(1 for v in per_test.values() if v["verdict"] == "flaky"),
        "n_green": len(green_nodes),
        "n_broken": sum(1 for v in per_test.values() if v["verdict"] == "broken_test"),
        "buggy_passed": sum(1 for v in per_test.values() if v["buggy_stable"] and v["buggy"] == "passed"),
        "buggy_total": len(per_test),
        "fixed_passed": sum(1 for v in per_test.values() if v["fixed_stable"] and v["fixed"] == "passed"),
        "fixed_total": len(per_test),
        "green_fixed_junit_nodes": green_nodes,
        "per_test": per_test,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--bug-id", required=True)
    parser.add_argument("--buggy-cwd", required=True, type=Path)
    parser.add_argument("--fixed-cwd", required=True, type=Path)
    parser.add_argument("--test-args", required=True, help="pytest args, e.g. 'tests/test_generated.py -q'")
    parser.add_argument("--repeats", type=int, default=5, help="runs per side for reliability (default 5)")
    parser.add_argument("--work-dir", type=Path, default=Path("."), help="where to write the per-run junitxml reports")
    parser.add_argument("--json-out", type=Path, help="write the result as JSON to this path (the leaf's pass_rate/result.json)")
    args = parser.parse_args()

    test_file = next((t for t in shlex.split(args.test_args) if t.endswith(".py")), None)

    # check it compiles under the bug's python first
    if test_file is not None:
        compiled, compile_output = check_test_file_compiles(args.fixed_cwd, test_file)
        if not compiled:
            result = _degenerate("does_not_compile", args.repeats, compile_output=compile_output)
            _emit(args, result)
            print(f"{args.project} bug {args.bug_id}: does_not_compile")
            print(f"  {compile_output.strip()[:500]}")
            return 0

    buggy_runs = run_side_repeated(args.buggy_cwd, args.test_args, args.work_dir, "buggy", args.repeats)
    fixed_runs = run_side_repeated(args.fixed_cwd, args.test_args, args.work_dir, "fixed", args.repeats)

    result = compute_reliability(buggy_runs, fixed_runs)
    if test_file is not None and result["green_fixed_junit_nodes"]:
        # quote the ids, parametrized ones can contain spaces and quotes
        result["green_fixed_pytest_args"] = " ".join(
            shlex.quote(junit_to_pytest_node_id(test_file, n))
            for n in result["green_fixed_junit_nodes"]
        )
    else:
        result["green_fixed_pytest_args"] = None
    _emit(args, result)

    print(f"{args.project} bug {args.bug_id}: {result['verdict']} (green: {result['verdict_green']}, {args.repeats}x/side)")
    if result["verdict"] in ("uncollectable", "does_not_compile"):
        return 0
    print(f"  stable pass buggy {result['buggy_passed']}/{result['buggy_total']}, fixed {result['fixed_passed']}/{result['fixed_total']}, flaky {result['n_flaky']}")
    print(f"  green (coverage/mutation): {result['green_fixed_pytest_args']}")
    for node, info in result["per_test"].items():
        print(f"  {node}: buggy={info['buggy_outcomes']} fixed={info['fixed_outcomes']} -> {info['verdict']}")
    return 0


def _emit(args, result: dict) -> None:
    if args.json_out:
        write_result_json(args.json_out, {
            "metric": "pass_rate", "project": args.project, "bug_id": args.bug_id, "result": result,
        })


if __name__ == "__main__":
    sys.exit(main())

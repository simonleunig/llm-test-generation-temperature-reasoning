# Evaluates every generated test in the BugsInPy image, each in its bug's conda env.
#   1. pass rate and detection, 5 runs per checkout; this also gives the green
#      tests (pass on the fixed checkout in every run)
#   2. coverage and mutation score of the green tests on the fixed checkout
#      (mutmut stops if any selected test fails)
# Steps that already have a result.json are skipped.

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from paths import parse_leaf_dir
from results_io import read_result_json

TEST_NAME = "test_generated.py"  # copied to the checkout root


def load_fixtures(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_source_files(manifest: Path) -> dict:
    with manifest.open(newline="", encoding="utf-8") as f:
        return {f"{r['project']}/{r['bug_id']}": r["source_file"] for r in csv.DictReader(f)}


def pristine_source(fixed: Path, source_file: str) -> bytes:
    """The source file at the fixed commit. mutmut edits the checkout in place,
    and a killed run can leave a mutant behind."""
    info = (fixed / "bugsinpy_bug.info").read_text(encoding="utf-8")
    commit = re.search(r'fixed_commit_id\s*=\s*"([0-9a-f]+)"', info).group(1)
    return subprocess.run(["git", "-C", str(fixed), "show", f"{commit}:{source_file}"],
                          capture_output=True, check=True).stdout


def restore_source(fixed: Path, source_file: str, pristine: bytes) -> bool:
    """Restore the file if it changed. Returns True if it did."""
    path = fixed / source_file
    if path.read_bytes() == pristine:
        return False
    path.write_bytes(pristine)
    return True


def load_bug_weights(manifest: Path, weights_path) -> dict:
    """Weights for starting slow bugs first: from --schedule-weights if given,
    else the length of the focal function."""
    if weights_path and Path(weights_path).exists():
        return json.loads(Path(weights_path).read_text(encoding="utf-8"))
    weights = {}
    with manifest.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                w = max(int(r["fixed_end_line"]) - int(r["fixed_start_line"]), 0)
            except (KeyError, ValueError):
                w = 0
            weights[f"{r['project']}/{r['bug_id']}"] = w
    return weights


def run_in_env(env: str, scripts_dir: Path, script: str, args: list[str], timeout: float,
               pythonpath: str | None = None) -> subprocess.CompletedProcess:
    """Run a script with `conda run`. pythonpath makes the tests import the
    checkout instead of the installed package."""
    environ = dict(os.environ)
    if pythonpath:
        environ["PYTHONPATH"] = pythonpath + os.pathsep + environ.get("PYTHONPATH", "")
    cmd = ["conda", "run", "--no-capture-output", "-n", env, "python", str(scripts_dir / script), *args]
    # own process group, so a timeout also kills pytest/mutmut children
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, env=environ, start_new_session=True)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
    except subprocess.TimeoutExpired:
        # a hung test fails this leaf only, the run goes on
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        stdout, stderr = proc.communicate()
        return subprocess.CompletedProcess(
            cmd, 124, stdout or "", (stderr or "") + f"\nTIMEOUT: killed after {timeout}s (hung test)")


def _last_error(r) -> str:
    """Last useful line of a failed run's output."""
    lines = [l for l in ((r.stderr or "") + (r.stdout or "")).splitlines()
             if l.strip() and "See above for error" not in l]
    return lines[-1].strip()[:160] if lines else "no output"


def evaluate_leaf(leaf: Path, key, fx: dict, source_file: str, scripts_dir: Path,
                  manifest: Path, repeats: int, timeout: float, pass_timeout: float) -> str:
    test_src = leaf / TEST_NAME
    if not test_src.exists():
        return "no_test"

    buggy, fixed, env = Path(fx["buggy"]), Path(fx["fixed"]), fx["env"]

    # 1. pass rate, on both checkouts
    pr_json = leaf / "pass_rate" / "result.json"
    if not pr_json.exists():
        for cwd in (buggy, fixed):
            shutil.copy(test_src, cwd / TEST_NAME)
        r = run_in_env(env, scripts_dir, "function_pass_rate.py", [
            "--project", key.project, "--bug-id", key.bug_id,
            "--buggy-cwd", str(buggy), "--fixed-cwd", str(fixed),
            "--test-args", f"{TEST_NAME} -q", "--repeats", str(repeats),
            "--work-dir", str(leaf / "pass_rate"), "--json-out", str(pr_json),
        ], pass_timeout, pythonpath=os.pathsep.join(
            filter(None, [fx.get("buggy_pythonpath"), fx.get("pythonpath")])))
        if not pr_json.exists():
            return f"pass_rate_failed: {r.stderr.strip()[-200:]}"

    result = read_result_json(pr_json)["result"]
    green = result.get("green_fixed_pytest_args")
    if not green:
        return f"skipped_no_green ({result['verdict']})"

    # 2. coverage and mutation, green tests only, fixed checkout
    shutil.copy(test_src, fixed / TEST_NAME)
    common = ["--manifest", str(manifest), "--project", key.project, "--bug-id", key.bug_id,
              "--version", "fixed", "--source-file", source_file,
              "--run", "--cwd", str(fixed), "--test-args", f"{green} -q"]

    # skip a step if build_fixtures could not install its tool
    tools = fx.get("tools", {"coverage": True, "mutmut": True})

    errors, notes = [], []
    cov_json = leaf / "coverage" / "result.json"
    if not cov_json.exists():
        if not tools.get("coverage", True):
            notes.append("no_coverage_tool")
        else:
            r = run_in_env(env, scripts_dir, "function_coverage.py",
                           common + ["--coverage-xml", str(leaf / "coverage" / "coverage.xml"),
                                     "--json-out", str(cov_json),
                                     # needed for root-level modules like black.py
                                     "--source", fx.get("pythonpath", str(fixed))], pass_timeout,
                           pythonpath=fx.get("pythonpath"))
            if not cov_json.exists():
                errors.append("cov:" + _last_error(r))

    mut_json = leaf / "mutation" / "result.json"
    if not mut_json.exists():
        if not tools.get("mutmut", True):
            notes.append("no_mutmut_tool")
        else:
            r = run_in_env(env, scripts_dir, "function_mutation.py",
                           common + ["--tests-dir", ".",
                                     "--report", str(leaf / "mutation" / "mutmut_report.xml"),
                                     "--json-out", str(mut_json)], timeout,
                           pythonpath=fx.get("pythonpath"))
            if not mut_json.exists():
                errors.append("mut:" + _last_error(r))

    if errors:
        return "partial " + " | ".join(errors + notes)
    return "ok" + (" (" + ",".join(notes) + ")" if notes else "")


def clear_untested_mutation(leaves) -> int:
    """Delete mutation results that have untested mutants so they get re-run.
    This happens when mutmut's worker dies under load."""
    n = 0
    for leaf in leaves:
        mut_dir = leaf / "mutation"
        mut_json = mut_dir / "result.json"
        if not mut_json.exists():
            continue
        try:
            result = read_result_json(mut_json)["result"]
        except Exception:
            continue
        if result.get("by_status", {}).get("untested", 0) > 0:
            shutil.rmtree(mut_dir, ignore_errors=True)
            n += 1
    return n


def _evaluate_bug(bug, bug_leaves, fixtures, source_files, args, lock, progress):
    """Evaluate all leaves of one bug in order (they share one checkout). The
    source file is restored before each leaf and after the last."""
    out = []
    if bug in fixtures:
        fixed = Path(fixtures[bug]["fixed"])
        pristine = pristine_source(fixed, source_files[bug])
    for leaf, key in bug_leaves:
        if bug not in fixtures:
            status = "no_fixture"
        else:
            restored = restore_source(fixed, source_files[bug], pristine)
            status = evaluate_leaf(leaf, key, fixtures[bug], source_files[bug],
                                   args.scripts_dir, args.manifest, args.repeats,
                                   args.timeout, args.pass_timeout)
            if restored:
                status += " (restored mutated source)"
        out.append((key, status))
        with lock:
            progress[0] += 1
            print(f"[{progress[0]}/{progress[1]}] {bug} t{key.temperature} gen{key.generation}: {status}",
                  flush=True)
    if bug in fixtures:
        restore_source(fixed, source_files[bug], pristine)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", required=True, type=Path)
    p.add_argument("--fixtures", required=True, type=Path, help="JSON: bug -> {buggy, fixed, env}")
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--scripts-dir", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--timeout", type=float, default=1800,
                   help="mutation timeout per test file (s)")
    p.add_argument("--pass-timeout", type=float, default=600,
                   help="pass rate and coverage timeout (s)")
    p.add_argument("--limit", type=int, help="only the first N leaves (smoke run)")
    p.add_argument("--bugs", nargs="+", help="only these bugs")
    p.add_argument("--workers", type=int, default=4,
                   help="bugs in parallel; too many leaves mutants untested")
    p.add_argument("--schedule-weights", type=Path,
                   help="JSON {project/bug: weight}, heaviest first")
    p.add_argument("--rerun-untested", action="store_true",
                   help="redo mutation results with untested mutants, one at a time")
    args = p.parse_args()
    if args.rerun_untested:
        args.workers = 1

    fixtures = load_fixtures(args.fixtures)
    source_files = load_source_files(args.manifest)
    leaves = sorted(p for p in args.results_root.glob("llm=*/template=*/*/*/t*/gen*") if p.is_dir())
    if args.bugs:
        leaves = [l for l in leaves if f"{l.parts[-4]}/{l.parts[-3]}" in args.bugs]
    if args.limit:
        leaves = leaves[: args.limit]

    if args.rerun_untested:
        cleared = clear_untested_mutation(leaves)
        print(f"rerun-untested: cleared {cleared} leaf/leaves with untested mutants; "
              f"re-running them serially")

    # bugs run in parallel, leaves of one bug one after another
    by_bug: "OrderedDict[str, list]" = OrderedDict()
    for leaf in leaves:
        key = parse_leaf_dir(args.results_root, leaf)
        by_bug.setdefault(f"{key.project}/{key.bug_id}", []).append((leaf, key))

    weights = load_bug_weights(args.manifest, args.schedule_weights)
    ordered_bugs = sorted(by_bug.items(), key=lambda kv: weights.get(kv[0], 0), reverse=True)

    counts: dict[str, int] = {}
    lock = threading.Lock()
    progress = [0, len(leaves)]
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(_evaluate_bug, bug, bl, fixtures, source_files, args, lock, progress)
                   for bug, bl in ordered_bugs]
        for fut in as_completed(futures):
            for key, status in fut.result():
                short = status.split(":")[0].split(" ")[0]
                counts[short] = counts.get(short, 0) + 1

    print(f"\ndone ({len(by_bug)} bugs, {args.workers} workers): {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

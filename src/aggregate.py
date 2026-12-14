# Collects every leaf's results into two CSVs:
#   file_level.csv - one row per generated test file
#   test_level.csv - one row per test function in it
# Missing results stay empty.

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import sys
from pathlib import Path

from paths import parse_leaf_dir
from results_io import read_result_json

FILE_LEVEL_FIELDS = [
    "llm", "template", "project", "bug_id", "temperature", "generation",
    "model_id", "template_name", "seed",
    "cov_line_pct", "cov_executed_lines", "cov_total_statements",
    "cov_branch_pct", "cov_executed_branches", "cov_total_branches", "cov_fuzzy_match",
    "mut_score_pct", "mut_killed", "mut_survived", "mut_total_scored",
    # mut_untested > 0: mutmut skipped mutants, rerun that leaf
    "mut_untested", "mut_suspicious",
    # number of `def test*` in the file (not collected nodes), and whether it parses
    "n_tests_written", "code_parses",
    # from the provider's usage block; completion tokens include reasoning tokens
    "gen_prompt_tokens", "gen_completion_tokens", "gen_total_tokens",
    "gen_reasoning_tokens", "gen_elapsed_s", "gen_finish_reason",
    "gen_test_sha",
    "pr_verdict", "pr_verdict_green", "pr_repeats",
    "pr_n_tests", "pr_n_green", "pr_n_flaky", "pr_n_broken",
    "pr_buggy_passed", "pr_buggy_total", "pr_fixed_passed", "pr_fixed_total",
    # per-bug flags from the manifest
    "leak_n_comments_removed", "leak_docstring_changed",
]

TEST_LEVEL_FIELDS = [
    "llm", "template", "project", "bug_id", "temperature", "generation",
    "test_nodeid", "verdict",
    "buggy_outcome", "buggy_stable", "buggy_outcomes",
    "fixed_outcome", "fixed_stable", "fixed_outcomes",
    "buggy_message", "fixed_message",
]


def find_leaves(results_root: Path) -> list[Path]:
    return sorted(p for p in results_root.glob("llm=*/template=*/*/*/t*/gen*") if p.is_dir())


def _result(metrics: dict, name: str):
    envelope = metrics.get(name)
    return envelope.get("result") if envelope else None


def load_leaf(leaf_path: Path) -> tuple[dict | None, dict]:
    metadata = None
    meta_path = leaf_path / "metadata.json"
    if meta_path.exists():
        metadata = read_result_json(meta_path)

    metrics = {}
    for name in ("coverage", "mutation", "pass_rate"):
        p = leaf_path / name / "result.json"
        if p.exists():
            metrics[name] = read_result_json(p)
    return metadata, metrics


def load_leakage(path: Path | None) -> dict[tuple[str, str], dict]:
    if not path:
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {(r["project"], r["bug_id"]): r for r in csv.DictReader(f)}


def written_test_stats(leaf: Path) -> dict:
    src = leaf / "test_generated.py"
    if not src.exists():
        return {"n_tests_written": 0, "code_parses": None}
    try:
        tree = ast.parse(src.read_text(encoding="utf-8"))
    except SyntaxError:
        return {"n_tests_written": None, "code_parses": False}
    n = sum(1 for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name.startswith("test"))
    return {"n_tests_written": n, "code_parses": True}


def generation_cost(meta: dict) -> dict:
    usage = meta.get("usage") or {}
    return {
        "gen_prompt_tokens": usage.get("prompt_tokens"),
        "gen_completion_tokens": usage.get("completion_tokens"),
        "gen_total_tokens": usage.get("total_tokens"),
        "gen_reasoning_tokens": usage.get("reasoning_tokens"),
        "gen_elapsed_s": meta.get("elapsed_s"),
        "gen_finish_reason": meta.get("finish_reason"),
    }


def test_file_sha(leaf: Path) -> dict:
    src = leaf / "test_generated.py"
    if not src.exists():
        return {"gen_test_sha": None}
    return {"gen_test_sha": hashlib.sha256(src.read_bytes()).hexdigest()[:16]}


def file_level_row(key, leaf: Path, metadata: dict | None, metrics: dict, leakage: dict | None = None) -> dict:
    meta = metadata or {}
    temperature = meta.get("temperature")
    if temperature is None:
        temperature = float(key.temperature)

    cov = _result(metrics, "coverage")
    mut = _result(metrics, "mutation")
    pr = _result(metrics, "pass_rate")

    row = {
        "llm": key.llm, "template": key.template, "project": key.project,
        "bug_id": key.bug_id, "temperature": temperature, "generation": key.generation,
        "model_id": meta.get("model_id"),
        "template_name": meta.get("template_name"),
        "seed": meta.get("seed"),
        **written_test_stats(leaf),
        **generation_cost(meta),
        **test_file_sha(leaf),
    }
    leak = (leakage or {}).get((key.project, str(key.bug_id)))
    if leak:
        row.update({
            "leak_n_comments_removed": int(leak["n_comments_removed"]),
            "leak_docstring_changed": leak["docstring_changed"],
        })
    if cov:
        row.update({
            "cov_line_pct": cov["line_coverage_pct"], "cov_executed_lines": cov["executed_lines"],
            "cov_total_statements": cov["total_statements"], "cov_branch_pct": cov["branch_coverage_pct"],
            "cov_executed_branches": cov["executed_branches"], "cov_total_branches": cov["total_branches"],
            "cov_fuzzy_match": cov["fuzzy_match"],
        })
    if mut:
        row.update({
            "mut_score_pct": mut["mutation_score_pct"], "mut_killed": mut["killed"],
            "mut_survived": mut["survived"], "mut_total_scored": mut["total_scored"],
            "mut_untested": mut.get("by_status", {}).get("untested", 0),
            "mut_suspicious": mut.get("by_status", {}).get("ok_suspicious", 0),
        })
    if pr:
        row.update({
            "pr_verdict": pr["verdict"],
            "pr_verdict_green": pr.get("verdict_green"),
            "pr_repeats": pr.get("repeats"),
            "pr_n_tests": pr.get("n_tests"),
            "pr_n_green": pr.get("n_green"),
            "pr_n_flaky": pr.get("n_flaky"),
            "pr_n_broken": pr.get("n_broken"),
            "pr_buggy_passed": pr["buggy_passed"],
            "pr_buggy_total": pr["buggy_total"], "pr_fixed_passed": pr["fixed_passed"],
            "pr_fixed_total": pr["fixed_total"],
        })
    return row


def test_level_rows(key, metrics: dict) -> list[dict]:
    pr = _result(metrics, "pass_rate")
    if not pr:
        return []

    rows = []
    for nodeid, info in pr.get("per_test", {}).items():
        rows.append({
            "llm": key.llm, "template": key.template, "project": key.project,
            "bug_id": key.bug_id, "temperature": float(key.temperature), "generation": key.generation,
            "test_nodeid": nodeid, "verdict": info["verdict"],
            "buggy_outcome": info["buggy"], "buggy_stable": info["buggy_stable"],
            "buggy_outcomes": ",".join(info["buggy_outcomes"]),
            "fixed_outcome": info["fixed"], "fixed_stable": info["fixed_stable"],
            "fixed_outcomes": ",".join(info["fixed_outcomes"]),
            "buggy_message": info.get("buggy_message"), "fixed_message": info.get("fixed_message"),
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path, help="folder for the CSVs")
    parser.add_argument("--manifest", type=Path,
                        help="manifest .csv, adds the leakage columns")
    args = parser.parse_args()

    leaves = find_leaves(args.results_root)
    leakage = load_leakage(args.manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    file_rows, test_rows = [], []
    for leaf in leaves:
        key = parse_leaf_dir(args.results_root, leaf)
        metadata, metrics = load_leaf(leaf)

        # warn if metadata.json does not match the folder it is in
        if metadata and metadata.get("leaf"):
            declared = metadata["leaf"]
            for field in ("llm", "template", "project", "bug_id", "temperature", "generation"):
                if str(declared.get(field)) != str(getattr(key, field)):
                    print(f"WARNING: {leaf}: metadata leaf.{field}={declared.get(field)!r} != path {getattr(key, field)!r}", file=sys.stderr)

        file_rows.append(file_level_row(key, leaf, metadata, metrics, leakage))
        test_rows.extend(test_level_rows(key, metrics))

    file_csv = args.out_dir / "file_level.csv"
    with file_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FILE_LEVEL_FIELDS)
        writer.writeheader()
        writer.writerows(file_rows)

    test_csv = args.out_dir / "test_level.csv"
    with test_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TEST_LEVEL_FIELDS)
        writer.writeheader()
        writer.writerows(test_rows)

    print(f"{len(leaves)} leaf/leaves -> {len(file_rows)} file rows, {len(test_rows)} test rows")
    print(f"  {file_csv}")
    print(f"  {test_csv}")

    untested_leaves = [r for r in file_rows if int(r.get("mut_untested") or 0) > 0]
    if untested_leaves:
        print(f"\n  !! {len(untested_leaves)} leaf/leaves have UNTESTED mutants - mutation score "
              f"unreliable, rerun these:", file=sys.stderr)
        for r in untested_leaves:
            print(f"     {r['llm']}/{r['template']}/{r['project']}/{r['bug_id']} "
                  f"t{r['temperature']} gen{r['generation']}: mut_untested={r['mut_untested']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

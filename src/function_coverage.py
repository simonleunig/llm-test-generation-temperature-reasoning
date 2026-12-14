# Line and branch coverage of the focal function, read from `coverage xml` over
# the line range in the manifest. The range leaves out the def and decorator
# lines, so an uncalled function gets 0%. (Old coverage.py versions in some bug
# envs cannot give per-function JSON.)

import argparse
import re
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional, Tuple

from manifest_utils import lookup_manifest_row
from results_io import write_result_json

_CONDITION_RE = re.compile(r"\((\d+)/(\d+)\)")


class CoverageRunError(Exception):
    """pytest itself failed, not just a test."""


def run_coverage(
    cwd: Path,
    test_args: str,
    coverage_xml_path: Optional[Path] = None,
    source: Optional[str] = None,
    timeout: float = 1800,
) -> Path:
    """coverage run --branch -m pytest, then coverage xml. Returns the xml path.
    `source` is needed for single-module projects like black.py, which coverage
    otherwise does not measure."""
    if coverage_xml_path is None:
        coverage_xml_path = cwd / "coverage.xml"
    coverage_xml_path.parent.mkdir(parents=True, exist_ok=True)

    coverage_data_file = cwd / ".coverage"
    if coverage_data_file.exists():
        coverage_data_file.unlink()

    source_args = ["--source", source] if source else []
    result = subprocess.run(
        # the same -o overrides as pytest_junit.run_pytest_junit
        ["coverage", "run", "--branch", *source_args, "-m", "pytest", "-o", "addopts=",
         "-o", "python_classes=Test", *shlex.split(test_args)],
        cwd=cwd,
        timeout=timeout,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    output_txt = coverage_xml_path.parent / "coverage_run_output.txt"
    output_txt.write_text("=== coverage run (pytest) ===\n"
                          + (result.stdout or "") + (result.stderr or ""), encoding="utf-8")
    # 0 and 1 both mean the tests ran
    if result.returncode not in (0, 1):
        raise CoverageRunError(
            f"pytest failed for {test_args!r} (exit {result.returncode}): "
            f"{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
        )

    # --fail-under=0: some projects set a coverage threshold (cookiecutter 85).
    # -i: skip .py files that do not parse (black ships some as test data).
    xml = subprocess.run(
        ["coverage", "xml", "-i", "--fail-under=0", "-o", str(coverage_xml_path)],
        cwd=cwd, timeout=timeout, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    with output_txt.open("a", encoding="utf-8") as f:
        f.write("\n=== coverage xml ===\n" + (xml.stdout or "") + (xml.stderr or ""))
    if xml.returncode != 0:
        # nothing under --source ran: write an empty report (0% coverage)
        if "No data was collected" in (xml.stdout + xml.stderr):
            coverage_xml_path.write_text("<coverage><packages></packages></coverage>\n")
        else:
            raise CoverageRunError(f"coverage xml failed: {(xml.stdout + xml.stderr)[-1000:]}")

    return coverage_xml_path


def _parse_condition_coverage(value: str) -> Tuple[int, int]:
    # "50% (1/2)" -> (1, 2)
    m = _CONDITION_RE.search(value)
    if not m:
        return (0, 0)
    return int(m.group(1)), int(m.group(2))


def _resolve_class_element(tree: ET.ElementTree, source_path: str):
    """Returns (element, matched by path suffix). (None, False) if the file is
    not in the report, i.e. it never ran."""
    def suffix_match(a: str, b: str) -> bool:
        # match whole path components ('httputil.py' must not match 'util.py')
        return a == b or a.endswith("/" + b) or b.endswith("/" + a)

    classes = [c for c in tree.iter("class") if c.get("filename")]
    exact = [c for c in classes if c.get("filename") == source_path]
    if len(exact) == 1:
        return exact[0], False
    matches = [c for c in classes if suffix_match(source_path, c.get("filename"))]
    if len(matches) == 1:
        return matches[0], True
    if len(matches) == 0:
        return None, False
    raise KeyError(f"Ambiguous source {source_path!r} in coverage xml (candidates: {[c.get('filename') for c in matches]})")


def compute_function_coverage(source_path: str, coverage_xml_path: Path, start_line: int, end_line: int) -> dict:
    tree = ET.parse(coverage_xml_path)
    class_el, fuzzy_match = _resolve_class_element(tree, source_path)
    if class_el is None:
        # file never ran; statement count unknown, so the pct stays None
        return {
            "fuzzy_match": False, "source_executed": False,
            "start_line": start_line, "end_line": end_line,
            "executed_lines": 0, "missing_lines": 0, "total_statements": 0,
            "line_coverage_pct": None, "executed_branches": 0,
            "missing_branches": 0, "total_branches": 0, "branch_coverage_pct": None,
        }

    exec_lines = 0
    miss_lines = 0
    covered_branches = 0
    total_branches = 0

    for line_el in class_el.iter("line"):
        ln = int(line_el.get("number"))
        if not (start_line <= ln <= end_line):
            continue
        if int(line_el.get("hits", "0")) > 0:
            exec_lines += 1
        else:
            miss_lines += 1
        if line_el.get("branch") == "true":
            covered, total = _parse_condition_coverage(line_el.get("condition-coverage", ""))
            covered_branches += covered
            total_branches += total

    total_lines = exec_lines + miss_lines
    return {
        "fuzzy_match": fuzzy_match,
        "source_executed": True,
        "start_line": start_line,
        "end_line": end_line,
        "executed_lines": exec_lines,
        "missing_lines": miss_lines,
        "total_statements": total_lines,
        "line_coverage_pct": (100.0 * exec_lines / total_lines) if total_lines else None,
        "executed_branches": covered_branches,
        "missing_branches": total_branches - covered_branches,
        "total_branches": total_branches,
        "branch_coverage_pct": (100.0 * covered_branches / total_branches) if total_branches else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="ast_same_function_manifest_with_code.csv")
    parser.add_argument("--project", required=True)
    parser.add_argument("--bug-id", required=True)
    parser.add_argument("--version", required=True, choices=["buggy", "fixed"])
    parser.add_argument(
        "--coverage-xml", type=Path, help="parse an existing coverage.xml"
    )
    parser.add_argument("--source-file", required=True, help="path as it appears in the coverage xml (or a suffix of it)")
    parser.add_argument(
        "--run",
        action="store_true",
        help="run coverage (needs --cwd, --test-args)",
    )
    parser.add_argument("--cwd", type=Path, help="the bug's checked-out + compiled repo root")
    parser.add_argument("--source", help="checkout source root to pin coverage to (the PYTHONPATH dir); "
                        "without it a root-level module like black.py is not measured")
    parser.add_argument("--test-args", help="pytest args, e.g. 'tests/test_foo.py -x -q'")
    parser.add_argument("--json-out", type=Path, help="write the result as JSON to this path (the leaf's coverage/result.json)")
    args = parser.parse_args()

    row = lookup_manifest_row(args.manifest, args.project, args.bug_id)
    start_line = int(row[f"{args.version}_start_line"])
    end_line = int(row[f"{args.version}_end_line"])

    if args.run:
        missing = [n for n, v in [("--cwd", args.cwd), ("--test-args", args.test_args)] if not v]
        if missing:
            parser.error(f"--run requires {', '.join(missing)}")
        coverage_xml_path = args.coverage_xml or (args.cwd / "coverage.xml")
        run_coverage(args.cwd, args.test_args, coverage_xml_path=coverage_xml_path, source=args.source)
    elif args.coverage_xml:
        coverage_xml_path = args.coverage_xml
    else:
        parser.error("pass either --coverage-xml <existing file> or --run (with --cwd/--test-args)")

    result = compute_function_coverage(args.source_file, coverage_xml_path, start_line, end_line)
    if args.json_out:
        write_result_json(args.json_out, {
            "metric": "coverage",
            "project": args.project,
            "bug_id": args.bug_id,
            "version": args.version,
            "function": row["function"],
            "source_file": args.source_file,
            "result": result,
        })
    line_pct = f"{result['line_coverage_pct']:.1f}%" if result["line_coverage_pct"] is not None else "n/a"
    branch_pct = f"{result['branch_coverage_pct']:.1f}%" if result["branch_coverage_pct"] is not None else "n/a"
    print(f"{args.project} bug {args.bug_id} ({args.version}) {row['function']}")
    print(f"  lines    {result['executed_lines']}/{result['total_statements']} ({line_pct})")
    print(f"  branches {result['executed_branches']}/{result['total_branches']} ({branch_pct})")

    if result["fuzzy_match"]:
        print(f"WARNING: {args.source_file!r} matched via path suffix, not an exact path - verify manually", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())

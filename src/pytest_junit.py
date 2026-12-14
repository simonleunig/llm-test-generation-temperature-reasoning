# Runs pytest with --junitxml and parses the result. Must stay Python 3.6
# compatible, since it runs inside each bug's env.
# pytest exit codes: 0 passed, 1 failures, 2 collection error, 5 no tests,
# 3/4 internal or usage error.

import os
import shlex
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Tuple

MISSING_OUTCOME = {"outcome": "missing", "message": None, "text": None}


class PytestRunError(Exception):
    """pytest exit code 3 or 4."""


def check_test_file_compiles(cwd: Path, test_file: str, timeout: float = 60) -> Tuple[bool, str]:
    """py_compile with the bug's own python. Returns (ok, output)."""
    result = subprocess.run(
        ["python", "-m", "py_compile", test_file],
        cwd=cwd,
        timeout=timeout,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    return result.returncode == 0, result.stdout + result.stderr


def junit_to_pytest_node_id(test_file: str, junit_nodeid: str) -> str:
    """junit 'classname::name' -> pytest node id 'tests/test_x.py::TestFoo::test_bar'."""
    classname, _, name = junit_nodeid.rpartition("::")
    module = Path(test_file).stem
    parts = classname.split(".") if classname else []
    if module in parts:
        class_parts = parts[parts.index(module) + 1 :]
    else:
        class_parts = []
    return "::".join([test_file, *class_parts, name])


def own_pythonpath(cwd: Path, pythonpath: str) -> str:
    """Keep only PYTHONPATH entries inside cwd, so each run imports its own
    checkout (matters for ansible, whose code is under lib/)."""
    return os.pathsep.join(p for p in pythonpath.split(os.pathsep)
                           if p and (Path(p) == cwd or cwd in Path(p).parents))


def run_pytest_junit(cwd: Path, test_args: str, junit_path: Path, timeout: float = 1800) -> Tuple[int, str]:
    """Returns (exit code, output). The bug's conda env must be active."""
    result = subprocess.run(
        # ignore project pytest options (cookiecutter adds --cov); scrapy's
        # pytest.ini clears python_classes, so set it back to the default
        ["python", "-m", "pytest", "-o", "addopts=", "-o", "python_classes=Test",
         *shlex.split(test_args), f"--junitxml={junit_path}"],
        cwd=cwd,
        env=dict(os.environ, PYTHONPATH=own_pythonpath(cwd, os.environ.get("PYTHONPATH", ""))),
        timeout=timeout,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    if result.returncode in (3, 4):
        raise PytestRunError(
            f"pytest failed for {test_args!r} in {cwd} (exit {result.returncode}): "
            f"{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
        )
    return result.returncode, result.stdout + result.stderr


def parse_junit_outcomes(junit_path: Path, exit_code: int, captured_output: str = "") -> Dict[str, dict]:
    """{nodeid: {outcome, message, text}}. Exit 2 or 5 gives one '<collection>' entry."""
    if exit_code == 2:
        return {"<collection>": {"outcome": "collection_error", "message": None, "text": captured_output}}
    if exit_code == 5:
        return {"<collection>": {"outcome": "no_tests_collected", "message": None, "text": captured_output}}

    tree = ET.parse(junit_path)
    outcomes: Dict[str, dict] = {}
    for testcase in tree.iter("testcase"):
        classname = testcase.get("classname", "")
        name = testcase.get("name", "")
        nodeid = f"{classname}::{name}" if classname else name

        error_el = testcase.find("error")
        failure_el = testcase.find("failure")
        skipped_el = testcase.find("skipped")
        if error_el is not None:
            outcomes[nodeid] = {"outcome": "error", "message": error_el.get("message"), "text": error_el.text}
        elif failure_el is not None:
            outcomes[nodeid] = {"outcome": "failed", "message": failure_el.get("message"), "text": failure_el.text}
        elif skipped_el is not None:
            outcomes[nodeid] = {"outcome": "skipped", "message": skipped_el.get("message"), "text": skipped_el.text}
        else:
            outcomes[nodeid] = {"outcome": "passed", "message": None, "text": None}
    return outcomes

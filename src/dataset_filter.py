# Builds the dataset from BugsInPy:
# - candidates: patches that change exactly one non-test .py file and no test file
# - keeps bugs the reproduction index marks buggy=fail, fixed=pass
# - keeps bugs whose change sits in one function (same qualified name in both versions)
# - writes the manifest (CSV + JSONL) with buggy/fixed function source and prompt context,
#   plus audit CSVs with the reason for every rejection

from __future__ import annotations

import ast
import csv
import json
import os
import re
import subprocess
import time
import threading
import shutil
import random
import warnings
import signal
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from minimal_context import build_minimal_context, module_import_path_from_source_file
from render_messages import dedent_function
from strip_comments import strip_fix_added_comments


# -------------------- Config --------------------

# only the first N candidates (env var N); None = all
N: Optional[int] = None

# truncate function source in the CSV; None = keep all
MAX_FUNC_CHARS: Optional[int] = None

BASE_MANIFEST_NAME = "ast_same_function_manifest.csv"
ENRICHED_MANIFEST_NAME = "ast_same_function_manifest_with_code.csv"
ENRICHED_JSONL_MANIFEST_NAME = "ast_same_function_manifest_with_code.jsonl"
AUDIT_MANIFEST_NAME = "ast_same_function_audit.csv"
PREFILTER_AUDIT_MANIFEST_NAME = "ast_same_function_prefilter_audit.csv"

EXPORT_AUDIT_CSV: bool = True

# identical buggy/fixed text means the change is outside the function
SKIP_IDENTICAL_EXTRACTED_FUNCTIONS: bool = True

EXCLUDE_FALLBACK_FROM_EXPORT: bool = False

LOG_PROGRESS: bool = True

# kill a checkout after this many seconds without output, then retry
CHECKOUT_IDLE_TIMEOUT: int = 600
MAX_CHECKOUT_ATTEMPTS: int = 5
RETRY_BACKOFF_BASE: float = 2.0
RETRY_BACKOFF_JITTER: float = 0.5


def _parse_env_bool(val: Optional[str], default: bool) -> bool:
    if val is None:
        return default
    s = val.strip().lower()
    if s in {"1", "true", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "no", "n", "off"}:
        return False
    return default


CLEANUP_CHECKOUTS: bool = _parse_env_bool(os.environ.get("CLEANUP_CHECKOUTS"), True)


def _parse_env_limit(val: Optional[str], default: Optional[int]) -> Optional[int]:
    if val is None:
        return default
    try:
        parsed = int(val.strip())
    except Exception:
        return default
    if parsed < 0:
        raise ValueError("N must be >= 0")
    return parsed


N = _parse_env_limit(os.environ.get("N"), N)

# BugsInPy is cloned in the Docker image
BUGSINPY_ROOT = Path(os.environ.get("BUGSINPY_ROOT", "/home/user/BugsInPy"))
BUGSINPY_WORKDIR = Path(os.environ.get("BUGSINPY_WORKDIR", "/home/user/BugsInPy/temp/ast_work"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/outputs"))


# -------------------- BugsInPy location --------------------


def _require_bugsinpy_root(root: Path) -> None:
    projects_dir = root / "projects"
    bin_dir = root / "framework" / "bin"
    if not projects_dir.is_dir() or not bin_dir.is_dir():
        raise RuntimeError(
            "BUGSINPY_ROOT is invalid. Expected projects/ and framework/bin under: "
            f"{root}"
        )


def _ensure_output_dir(path: Path) -> Path:
    try:
        path.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        raise RuntimeError(f"Could not create OUTPUT_DIR at {path}: {exc}")
    if not path.is_dir():
        raise RuntimeError(f"OUTPUT_DIR is not a directory: {path}")
    return path


_require_bugsinpy_root(BUGSINPY_ROOT)
OUTPUT_DIR = _ensure_output_dir(OUTPUT_DIR)

PROJECTS_DIR = BUGSINPY_ROOT / "projects"
BIN_DIR = BUGSINPY_ROOT / "framework" / "bin"
# reproduction results; the study uses data/bugsinpy-index.csv
BUGSINPY_INDEX = Path(os.environ.get("BUGSINPY_INDEX", str(PROJECTS_DIR / "bugsinpy-index.csv")))

os.environ["PATH"] = str(BIN_DIR) + os.pathsep + os.environ.get("PATH", "")

print("BUGSINPY_ROOT:", BUGSINPY_ROOT)
print("PROJECTS_DIR exists:", PROJECTS_DIR.exists())
print("bin dir:", BIN_DIR)
print("BUGSINPY_INDEX:", BUGSINPY_INDEX)
print("BUGSINPY_WORKDIR:", BUGSINPY_WORKDIR)
print("OUTPUT_DIR:", OUTPUT_DIR)


def _which(cmd: str) -> Optional[str]:
    for p in os.environ.get("PATH", "").split(os.pathsep):
        cand = Path(p) / cmd
        if cand.exists() and os.access(cand, os.X_OK):
            return str(cand)
    return None


if _which("bugsinpy-checkout") is None:
    raise RuntimeError(
        "bugsinpy-checkout not found on PATH. Expected it under BugsInPy/framework/bin. "
        "Check BUGSINPY_ROOT detection above."
    )

class IdleTimeoutError(Exception):
    """bugsinpy-checkout produced no output for CHECKOUT_IDLE_TIMEOUT seconds."""
    def __init__(self, msg: str, *, attempts: int = 0, last_error: str = ""):
        super().__init__(msg)
        self.attempts = attempts
        self.last_error = last_error


def _log(message: str) -> None:
    if LOG_PROGRESS:
        print(message, flush=True)


def cleanup_bug_checkouts(project: str, bug_id: str, *, base_work_dir: Path) -> None:
    if not CLEANUP_CHECKOUTS:
        return
    for version in (0, 1):
        case_dir = base_work_dir / f"{project}_bug{bug_id}_v{version}"
        if not case_dir.exists():
            continue
        try:
            shutil.rmtree(case_dir)
        except Exception as exc:
            _log(f"  [cleanup warning] failed to delete {case_dir}: {exc}")


# -------------------- Patch scan: Option-A candidates --------------------


def is_test_path(path: str) -> bool:
    p = path.replace("\\", "/").lower()
    parts = [x for x in p.split("/") if x]
    if any(x in {"test", "tests", "testing"} for x in parts):
        return True
    base = parts[-1] if parts else p
    if base.startswith("test_") or base.endswith("_test.py"):
        return True
    return False


_DIFF_GIT_RE = re.compile(r"^diff --git a/(.*?) b/(.*)$")


@dataclass
class PatchFileChange:
    a_path: Optional[str]
    b_path: Optional[str]
    status: str  # modify, add, delete, rename, copy or unknown


def _normalize_devnull(p: Optional[str]) -> Optional[str]:
    if p is None:
        return None
    s = p.strip()
    if s in {"/dev/null", "dev/null"}:
        return None
    return s


def patch_file_changes(patch_text: str) -> list[PatchFileChange]:
    """Per-file changes in a git patch, enough to spot renames, adds and deletes."""

    changes: list[PatchFileChange] = []
    current: Optional[PatchFileChange] = None

    for raw in patch_text.splitlines():
        m = _DIFF_GIT_RE.match(raw)
        if m:
            if current is not None:
                changes.append(current)
            current = PatchFileChange(a_path=_normalize_devnull(m.group(1)), b_path=_normalize_devnull(m.group(2)), status="modify")
            continue

        if current is None:
            continue

        if raw.startswith("new file mode"):
            current.status = "add"
        elif raw.startswith("deleted file mode"):
            current.status = "delete"
        elif raw.startswith("rename from "):
            current.status = "rename"
            current.a_path = raw[len("rename from ") :].strip()
        elif raw.startswith("rename to "):
            current.status = "rename"
            current.b_path = raw[len("rename to ") :].strip()
        elif raw.startswith("copy from "):
            current.status = "copy"
            current.a_path = raw[len("copy from ") :].strip()
        elif raw.startswith("copy to "):
            current.status = "copy"
            current.b_path = raw[len("copy to ") :].strip()
        elif raw.startswith("--- "):
            p = raw[len("--- ") :].strip()
            if p.startswith("a/"):
                current.a_path = _normalize_devnull(p[len("a/") :])
            else:
                current.a_path = _normalize_devnull(p)
        elif raw.startswith("+++ "):
            p = raw[len("+++ ") :].strip()
            if p.startswith("b/"):
                current.b_path = _normalize_devnull(p[len("b/") :])
            else:
                current.b_path = _normalize_devnull(p)

    if current is not None:
        changes.append(current)

    return changes


def _effective_change_path(ch: PatchFileChange) -> Optional[str]:
    return ch.b_path or ch.a_path


def _is_supported_modify_in_place(ch: PatchFileChange) -> bool:
    p = _effective_change_path(ch)
    if not p:
        return False
    return ch.status == "modify" and ch.a_path is not None and ch.b_path is not None and ch.a_path == ch.b_path


def _option_a_skip_reason(changes: list[PatchFileChange], source_py: list[str], test_py: list[str], py_changes: list[PatchFileChange]) -> str:
    if not changes:
        return "no_patch_changes"
    unsupported = [ch for ch in py_changes if not _is_supported_modify_in_place(ch)]
    if unsupported:
        op_counts = Counter(ch.status for ch in unsupported)
        op = op_counts.most_common(1)[0][0] if op_counts else "unknown"
        return f"unsupported_python_file_op_{op}"
    if not py_changes:
        return "no_python_files_changed"
    if len(source_py) == 0 and len(test_py) > 0:
        return "only_test_python_files_changed"
    if len(source_py) > 1 and len(test_py) == 0:
        return "multiple_source_python_files_changed"
    if len(source_py) == 1 and len(test_py) > 0:
        return "source_and_test_python_files_changed"
    if len(source_py) > 1 and len(test_py) > 0:
        return "multiple_source_and_test_python_files_changed"
    return "other_not_option_a"


def _read_bug_info(path: Path) -> dict[str, str]:
    info: dict[str, str] = {}
    if not path.exists():
        return info
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        key, val = s.split("=", 1)
        info[key.strip()] = val.strip().strip('"')
    return info


def load_reproduction_index(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    if not path.exists():
        raise RuntimeError(
            "BugsInPy reproduction index is missing. Expected a refreshed or bundled "
            f"index at: {path}. Copy your reproduced bugsinpy-index.csv there or "
            "set BUGSINPY_INDEX to the CSV you want to use."
        )

    index: dict[tuple[str, str], dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.DictReader(f)
        expected = {"repo", "bugid", "version", "result"}
        if not reader.fieldnames or not expected.issubset(set(reader.fieldnames)):
            raise RuntimeError(
                f"Invalid BugsInPy index header in {path}. Expected columns: "
                "repo, bugid, version, result"
            )

        for row in reader:
            project = (row.get("repo") or "").strip()
            bug_id = (row.get("bugid") or "").strip()
            version = (row.get("version") or "").strip().lower()
            result = (row.get("result") or "").strip().lower()
            if not project or not bug_id or version not in {"buggy", "fixed"}:
                continue
            bucket = index.setdefault((project, bug_id), {})
            previous = bucket.get(version)
            if previous is not None and previous != result:
                raise RuntimeError(
                    f"Conflicting BugsInPy index rows for {project} bug {bug_id} "
                    f"{version}: {previous!r} vs {result!r}"
                )
            bucket[version] = result

    return index


REPRO_INDEX = load_reproduction_index(BUGSINPY_INDEX)


def reproduction_verdict(project: str, bug_id: str) -> tuple[str, str, bool, str]:
    results = REPRO_INDEX.get((project, bug_id), {})
    buggy_result = results.get("buggy", "")
    fixed_result = results.get("fixed", "")
    repro_ok = buggy_result == "fail" and fixed_result == "pass"
    if repro_ok:
        reason = "ok"
    elif not results:
        reason = "missing_index_entry"
    elif not buggy_result:
        reason = "missing_buggy_result"
    elif not fixed_result:
        reason = "missing_fixed_result"
    else:
        reason = f"buggy_{buggy_result or 'missing'}_fixed_{fixed_result or 'missing'}"
    return buggy_result, fixed_result, repro_ok, reason


def _function_docstring(code: str) -> Optional[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return ast.get_docstring(node)
    return None


def leakage_fields(buggy_fn: str, fixed_fn: str) -> dict:
    """Comments added by the fix can describe the bug, so they are removed.
    fixed_function_prompt is the focal code as sent to the model."""
    buggy, fixed = dedent_function(buggy_fn), dedent_function(fixed_fn)
    stripped, removed = strip_fix_added_comments(buggy, fixed)
    return {
        "n_comments_removed": len(removed),
        "removed_comments": json.dumps(removed, ensure_ascii=False),
        # docstring changes are recorded, not removed
        "docstring_changed": _function_docstring(buggy) != _function_docstring(fixed),
        "fixed_function_prompt": stripped,
    }


@dataclass(frozen=True)
class Candidate:
    project: str
    bug_id: str
    source_file: str  # the one changed non-test .py file
    buggy_commit_id: str
    fixed_commit_id: str
    buggy_repro_result: str
    fixed_repro_result: str
    repro_ok: bool
    repro_reason: str


candidates: list[Candidate] = []
prefilter_rows: list[dict[str, str]] = []
scan_skips = Counter()
repro_skips = Counter()
total_bug_dirs = 0
missing_patch_files = 0

for project_dir in sorted([p for p in PROJECTS_DIR.iterdir() if p.is_dir()]):
    bugs_dir = project_dir / "bugs"
    if not bugs_dir.exists():
        continue
    for bug_dir in sorted([p for p in bugs_dir.iterdir() if p.is_dir()]):
        total_bug_dirs += 1
        patch_path = bug_dir / "bug_patch.txt"
        if not patch_path.exists():
            missing_patch_files += 1
            continue

        patch_text = patch_path.read_text(encoding="utf-8", errors="replace")
        changes = patch_file_changes(patch_text)

        py_changes = [ch for ch in changes if ((_effective_change_path(ch) or "").endswith(".py"))]

        py_files = [p for p in (_effective_change_path(ch) for ch in py_changes) if p]
        test_py = [f for f in py_files if is_test_path(f)]
        source_py = [f for f in py_files if not is_test_path(f)]

        # exactly one non-test .py file changed and no test file
        if not (len(source_py) == 1 and len(test_py) == 0):
            scan_skips[_option_a_skip_reason(changes, source_py, test_py, py_changes)] += 1
            continue

        buggy_repro_result, fixed_repro_result, repro_ok, repro_reason = reproduction_verdict(project_dir.name, bug_dir.name)
        info = _read_bug_info(bug_dir / "bug.info")
        prefilter_rows.append(
            {
                "project": project_dir.name,
                "bug_id": bug_dir.name,
                "source_file": source_py[0],
                "buggy_commit_id": info.get("buggy_commit_id", ""),
                "fixed_commit_id": info.get("fixed_commit_id", ""),
                "buggy_repro_result": buggy_repro_result,
                "fixed_repro_result": fixed_repro_result,
                "repro_ok": str(repro_ok),
                "repro_reason": repro_reason,
                "kept": str(repro_ok),
            }
        )
        if not repro_ok:
            repro_skips[repro_reason] += 1
            continue

        candidates.append(
            Candidate(
                project=project_dir.name,
                bug_id=bug_dir.name,
                source_file=source_py[0],
                buggy_commit_id=info.get("buggy_commit_id", ""),
                fixed_commit_id=info.get("fixed_commit_id", ""),
                buggy_repro_result=buggy_repro_result,
                fixed_repro_result=fixed_repro_result,
                repro_ok=repro_ok,
                repro_reason=repro_reason,
            )
        )

print("Loaded BugsInPy reproduction index entries:", len(REPRO_INDEX))
print("BugsInPy bug directories scanned:", total_bug_dirs)
if missing_patch_files:
    print("Skipped before Option-A scan (missing patch file):", missing_patch_files)
print("Option-A structural filter:")
print("  kept candidates (exactly 1 non-test .py, 0 test .py):", len(prefilter_rows))
print("  skipped before reproduction filtering:", sum(scan_skips.values()))
for reason, count in scan_skips.most_common():
    print(f"    {reason}: {count}")
print("Option-A candidates before reproduction filtering:", len(prefilter_rows))
print("Option-A reproducible candidates (1 source .py, 0 test .py, buggy=fail, fixed=pass):", len(candidates))
if repro_skips:
    print("Skipped non-reproducible Option-A candidates:")
    for reason, count in repro_skips.most_common():
        print(f"  {reason}: {count}")


# -------------------- Changed lines (hunks that only touch imports, comments or docstrings are ignored) --------------------

_HUNK_HDR_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")


def _is_ignorable_changed_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return True
    if s.startswith("#") or s.startswith("#!"):
        return True
    if s.startswith('"""') or s.startswith("'''"):
        return True
    if s.startswith("import ") or s.startswith("from "):
        return True
    return False


def _hunk_is_ignorable(changed_text_lines: list[str]) -> bool:
    if not changed_text_lines:
        return True
    return all(_is_ignorable_changed_line(l) for l in changed_text_lines)


@dataclass(frozen=True)
class DiffChangedLines:
    old_lines: frozenset[int]
    new_lines: frozenset[int]
    total_hunks: int
    ignored_hunks: int


def changed_line_numbers_for_file(patch_text: str, file_path: str) -> DiffChangedLines:
    in_file = False
    in_hunk = False
    old_lineno = 0
    new_lineno = 0

    total_hunks = 0
    ignored_hunks = 0

    old_changed_total: set[int] = set()
    new_changed_total: set[int] = set()

    old_changed_hunk: list[int] = []
    new_changed_hunk: list[int] = []
    changed_text_hunk: list[str] = []

    def flush_hunk() -> None:
        nonlocal old_changed_hunk, new_changed_hunk, changed_text_hunk, ignored_hunks
        if not in_hunk:
            old_changed_hunk = []
            new_changed_hunk = []
            changed_text_hunk = []
            return

        had_changes = bool(changed_text_hunk)
        if had_changes and _hunk_is_ignorable(changed_text_hunk):
            ignored_hunks += 1
        else:
            old_changed_total.update(old_changed_hunk)
            new_changed_total.update(new_changed_hunk)

        old_changed_hunk = []
        new_changed_hunk = []
        changed_text_hunk = []

    for raw in patch_text.splitlines():
        if raw.startswith("diff --git "):
            flush_hunk()
            in_file = False
            in_hunk = False
            continue

        if raw.startswith("+++ b/"):
            flush_hunk()
            in_hunk = False
            in_file = (raw[len("+++ b/") :].strip() == file_path)
            continue

        if not in_file:
            continue

        m = _HUNK_HDR_RE.match(raw)
        if m:
            flush_hunk()
            in_hunk = True
            total_hunks += 1
            old_lineno = int(m.group(1))
            new_lineno = int(m.group(3))
            continue

        if not in_hunk:
            continue

        if raw.startswith("--- ") or raw.startswith("+++ "):
            continue
        if raw.startswith("\\ No newline at end of file"):
            continue

        prefix = raw[:1]
        if prefix == " ":
            old_lineno += 1
            new_lineno += 1
        elif prefix == "-":
            old_changed_hunk.append(old_lineno)
            changed_text_hunk.append(raw[1:])
            old_lineno += 1
        elif prefix == "+":
            new_changed_hunk.append(new_lineno)
            changed_text_hunk.append(raw[1:])
            new_lineno += 1

    flush_hunk()
    return DiffChangedLines(
        old_lines=frozenset(old_changed_total),
        new_lines=frozenset(new_changed_total),
        total_hunks=total_hunks,
        ignored_hunks=ignored_hunks,
    )


# -------------------- Checkout + AST localization --------------------


def bugsinpy_checkout_quiet(project: str, bug_id: int, version: int, *, base_work_dir: Path) -> tuple[Path, int]:
    """Check out one version and return the repo root. Reuses an existing checkout."""
    assert version in (0, 1)

    case_dir = base_work_dir / f"{project}_bug{bug_id}_v{version}"
    case_dir.mkdir(parents=True, exist_ok=True)

    # already checked out (take the top-level .git, not a submodule's)
    git_dirs = sorted(case_dir.rglob(".git"), key=lambda p: len(p.parts))
    if git_dirs:
        _log(f"  [checkout cache hit] {project} bug {bug_id} v{version}")
        return git_dirs[0].parent, 1

    cmd = [
        "bugsinpy-checkout",
        "-p",
        project,
        "-i",
        str(bug_id),
        "-v",
        str(version),
        "-w",
        str(case_dir),
    ]
    last_error = ""
    for attempt in range(1, MAX_CHECKOUT_ATTEMPTS + 1):
        try:
            if case_dir.exists():
                shutil.rmtree(case_dir)
        except Exception:
            pass
        case_dir.mkdir(parents=True, exist_ok=True)

        checkout_start = time.time()
        _log(f"  [checkout start] {project} bug {bug_id} v{version} (attempt {attempt})")
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        last_activity = time.time()
        stdout_lines: list[str] = []
        stderr_lines: list[str] = []

        def _drain(stream, collector):
            nonlocal last_activity
            try:
                for line in iter(stream.readline, ""):
                    if not line:
                        break
                    collector.append(line)
                    last_activity = time.time()
            finally:
                try:
                    stream.close()
                except Exception:
                    pass

        t_out = threading.Thread(target=_drain, args=(p.stdout, stdout_lines), daemon=True)
        t_err = threading.Thread(target=_drain, args=(p.stderr, stderr_lines), daemon=True)
        t_out.start()
        t_err.start()

        rc = None
        try:
            while True:
                rc = p.poll()
                if rc is not None:
                    break
                if time.time() - last_activity > CHECKOUT_IDLE_TIMEOUT:
                    try:
                        # kill the process group so git dies too
                        if os.name == "nt":
                            p.kill()
                        else:
                            try:
                                os.killpg(p.pid, signal.SIGTERM)
                            except Exception:
                                pass
                            grace = 5.0
                            end = time.time() + grace
                            while time.time() < end:
                                if p.poll() is not None:
                                    break
                                time.sleep(0.1)
                            if p.poll() is None:
                                try:
                                    os.killpg(p.pid, signal.SIGKILL)
                                except Exception:
                                    pass
                    except Exception:
                        try:
                            p.kill()
                        except Exception:
                            pass
                    stdout = "".join(stdout_lines)
                    stderr = "".join(stderr_lines)
                    last_error = stderr or stdout
                    checkout_elapsed = time.time() - checkout_start
                    _log(f"  [checkout idle timeout] {project} bug {bug_id} v{version} attempt {attempt} after {checkout_elapsed:.1f}s (idle limit: {CHECKOUT_IDLE_TIMEOUT}s)")
                    if attempt == MAX_CHECKOUT_ATTEMPTS:
                        raise IdleTimeoutError(f"bugsinpy-checkout idle for >{CHECKOUT_IDLE_TIMEOUT}s", attempts=attempt, last_error=last_error)
                    backoff = (RETRY_BACKOFF_BASE ** (attempt - 1)) + random.uniform(0, RETRY_BACKOFF_JITTER)
                    _log(f"  [checkout retry] {project} bug {bug_id} v{version} sleeping {backoff:.1f}s before retry")
                    time.sleep(backoff)
                    break
                time.sleep(0.5)
        finally:
            t_out.join(timeout=1)
            t_err.join(timeout=1)
            stdout = "".join(stdout_lines)
            stderr = "".join(stderr_lines)

        if rc is None:
            rc = p.returncode

        checkout_elapsed = time.time() - checkout_start
        if rc is None:
            continue
        if rc != 0:
            last_error = stderr or stdout
            _log(f"  [checkout failed] {project} bug {bug_id} v{version} attempt {attempt} rc={rc}")
            if attempt == MAX_CHECKOUT_ATTEMPTS:
                raise RuntimeError(f"bugsinpy-checkout failed after {attempt} attempts (rc={rc})\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}")
            backoff = (RETRY_BACKOFF_BASE ** (attempt - 1)) + random.uniform(0, RETRY_BACKOFF_JITTER)
            _log(f"  [checkout retry] {project} bug {bug_id} v{version} sleeping {backoff:.1f}s before retry")
            time.sleep(backoff)
            continue

        git_dirs = sorted(case_dir.rglob(".git"), key=lambda p: len(p.parts))
        if git_dirs:
            _log(f"  [checkout done] {project} bug {bug_id} v{version} in {checkout_elapsed:.1f}s (attempt {attempt})")
            return git_dirs[0].parent, attempt

    raise RuntimeError(f"Could not find checked-out git repo under {case_dir} after {MAX_CHECKOUT_ATTEMPTS} attempts")


@dataclass(frozen=True)
class DefSpan:
    qualname: str
    start: int
    end: int


def _end_lineno_fallback(node: ast.AST) -> Optional[int]:
    end = getattr(node, "end_lineno", None)
    if isinstance(end, int):
        return end
    max_line: Optional[int] = getattr(node, "lineno", None)
    for child in ast.walk(node):
        ln = getattr(child, "lineno", None)
        if isinstance(ln, int):
            if max_line is None or ln > max_line:
                max_line = ln
    return max_line


def _decorator_start_lineno(node: ast.AST) -> Optional[int]:
    decos = getattr(node, "decorator_list", None)
    if not decos:
        return None
    starts = [getattr(d, "lineno", None) for d in decos]
    starts = [s for s in starts if isinstance(s, int)]
    return min(starts) if starts else None


def _start_lineno_including_decorators(node: ast.AST) -> Optional[int]:
    start = getattr(node, "lineno", None)
    deco_start = _decorator_start_lineno(node)
    if isinstance(deco_start, int) and (not isinstance(start, int) or deco_start < start):
        return deco_start
    return start if isinstance(start, int) else None


def _qual_join(qual: str, name: str) -> str:
    return f"{qual}.{name}" if qual else name


def iter_qualnamed_function_defs(tree: ast.AST) -> Iterable[tuple[str, ast.AST]]:
    """(qualname, node) for every function, nested ones included."""

    def visit(node: ast.AST, qual: str) -> Iterable[tuple[str, ast.AST]]:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                yield from visit(child, _qual_join(qual, child.name))
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_qual = _qual_join(qual, child.name)
                yield fn_qual, child
                yield from visit(child, fn_qual)
            else:
                yield from visit(child, qual)

    yield from visit(tree, "")


def collect_def_spans(tree: ast.AST) -> list[DefSpan]:
    spans: list[DefSpan] = []
    for qual, node in iter_qualnamed_function_defs(tree):
        start = _start_lineno_including_decorators(node)
        end = _end_lineno_fallback(node)
        if isinstance(start, int) and isinstance(end, int):
            spans.append(DefSpan(qualname=qual, start=start, end=end))
    spans.sort(key=lambda s: (s.end - s.start, s.start, s.qualname))
    return spans


def _body_start_lineno(node: ast.AST) -> Optional[int]:
    """First body line. The def line runs on import, so counting it would give an
    uncalled function one covered line."""
    body = getattr(node, "body", None)
    if not body:
        return None
    return getattr(body[0], "lineno", None)


def collect_body_spans(tree: ast.AST) -> list[DefSpan]:
    """Like collect_def_spans, but body lines only (used for coverage)."""
    spans: list[DefSpan] = []
    for qual, node in iter_qualnamed_function_defs(tree):
        start = _body_start_lineno(node)
        end = _end_lineno_fallback(node)
        if isinstance(start, int) and isinstance(end, int) and start <= end:
            spans.append(DefSpan(qualname=qual, start=start, end=end))
    spans.sort(key=lambda s: (s.end - s.start, s.start, s.qualname))
    return spans


def duplicate_qualnames(spans: list[DefSpan]) -> frozenset[str]:
    c = Counter(s.qualname for s in spans)
    return frozenset({q for q, n in c.items() if n > 1})


def map_lines_to_innermost_defs(lines: Iterable[int], spans: list[DefSpan]) -> frozenset[str]:
    lines = list(lines)
    if not lines:
        return frozenset({"<none>"})

    touched: set[str] = set()
    for ln in lines:
        # spans are sorted by size, so the first hit is the innermost function
        hit = None
        for sp in spans:
            if sp.start <= ln <= sp.end:
                hit = sp.qualname
                break
        touched.add(hit if hit is not None else "<module>")
    return frozenset(touched)


def _span_qualnames(spans: list[DefSpan]) -> frozenset[str]:
    return frozenset(s.qualname for s in spans)


def _ast_parse_quiet(src: str) -> ast.AST:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=SyntaxWarning)
        return ast.parse(src)


@dataclass(frozen=True)
class AstSameFunctionResult:
    project: str
    bug_id: str
    source_file: str
    old_defs: frozenset[str]
    new_defs: frozenset[str]
    ok_same_defname: bool
    parse_buggy_ok: bool
    parse_fixed_ok: bool
    total_hunks: int
    ignored_hunks: int
    used_fallback: bool
    fallback_reason: str
    reason: str
    buggy_checkout_attempts: int = 0
    fixed_checkout_attempts: int = 0
    checkout_last_error: str = ""


def ast_same_function_for_bug(project: str, bug_id: str, source_file: str, *, base_work_dir: Path) -> AstSameFunctionResult:
    patch_path = PROJECTS_DIR / project / "bugs" / bug_id / "bug_patch.txt"

    bug_start = time.time()
    _log(f"[bug start] {project} bug {bug_id} file {source_file}")

    try:
        patch_text = patch_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return AstSameFunctionResult(
            project=project,
            bug_id=bug_id,
            source_file=source_file,
            old_defs=frozenset({"<patch_read_error>"}),
            new_defs=frozenset({"<patch_read_error>"}),
            ok_same_defname=False,
            parse_buggy_ok=False,
            parse_fixed_ok=False,
            total_hunks=0,
            ignored_hunks=0,
            used_fallback=False,
            fallback_reason="",
            reason="patch_read_error",
            buggy_checkout_attempts=0,
            fixed_checkout_attempts=0,
            checkout_last_error="",
        )

    changed = changed_line_numbers_for_file(patch_text, source_file)

    bug_id_int = int(bug_id)

    buggy_checkout_attempts = 0
    fixed_checkout_attempts = 0
    last_checkout_error = ""
    try:
        buggy_repo, buggy_checkout_attempts = bugsinpy_checkout_quiet(project, bug_id_int, 0, base_work_dir=base_work_dir)
    except IdleTimeoutError as e:
        _log(f"[bug fail] {project} bug {bug_id} checkout_idle_timeout (buggy) after {time.time() - bug_start:.1f}s")
        return AstSameFunctionResult(
            project=project,
            bug_id=bug_id,
            source_file=source_file,
            old_defs=frozenset({"<checkout_idle_timeout>"}),
            new_defs=frozenset({"<checkout_idle_timeout>"}),
            ok_same_defname=False,
            parse_buggy_ok=False,
            parse_fixed_ok=False,
            total_hunks=changed.total_hunks,
            ignored_hunks=changed.ignored_hunks,
            used_fallback=False,
            fallback_reason="",
            reason="checkout_idle_timeout",
            buggy_checkout_attempts=e.attempts,
            fixed_checkout_attempts=0,
            checkout_last_error=e.last_error,
        )
    except Exception as e:
        _log(f"[bug fail] {project} bug {bug_id} checkout_failed (buggy) after {time.time() - bug_start:.1f}s")
        return AstSameFunctionResult(
            project=project,
            bug_id=bug_id,
            source_file=source_file,
            old_defs=frozenset({"<checkout_failed>"}),
            new_defs=frozenset({"<checkout_failed>"}),
            ok_same_defname=False,
            parse_buggy_ok=False,
            parse_fixed_ok=False,
            total_hunks=changed.total_hunks,
            ignored_hunks=changed.ignored_hunks,
            used_fallback=False,
            fallback_reason="",
            reason="checkout_failed",
            buggy_checkout_attempts=0,
            fixed_checkout_attempts=0,
            checkout_last_error=str(e)[:200],
        )

    try:
        fixed_repo, fixed_checkout_attempts = bugsinpy_checkout_quiet(project, bug_id_int, 1, base_work_dir=base_work_dir)
    except IdleTimeoutError as e:
        _log(f"[bug fail] {project} bug {bug_id} checkout_idle_timeout (fixed) after {time.time() - bug_start:.1f}s")
        return AstSameFunctionResult(
            project=project,
            bug_id=bug_id,
            source_file=source_file,
            old_defs=frozenset({"<checkout_idle_timeout>"}),
            new_defs=frozenset({"<checkout_idle_timeout>"}),
            ok_same_defname=False,
            parse_buggy_ok=False,
            parse_fixed_ok=False,
            total_hunks=changed.total_hunks,
            ignored_hunks=changed.ignored_hunks,
            used_fallback=False,
            fallback_reason="",
            reason="checkout_idle_timeout",
            buggy_checkout_attempts=buggy_checkout_attempts,
            fixed_checkout_attempts=e.attempts,
            checkout_last_error=e.last_error,
        )
    except Exception as e:
        _log(f"[bug fail] {project} bug {bug_id} checkout_failed (fixed) after {time.time() - bug_start:.1f}s")
        return AstSameFunctionResult(
            project=project,
            bug_id=bug_id,
            source_file=source_file,
            old_defs=frozenset({"<checkout_failed>"}),
            new_defs=frozenset({"<checkout_failed>"}),
            ok_same_defname=False,
            parse_buggy_ok=False,
            parse_fixed_ok=False,
            total_hunks=changed.total_hunks,
            ignored_hunks=changed.ignored_hunks,
            used_fallback=False,
            fallback_reason="",
            reason="checkout_failed",
            buggy_checkout_attempts=buggy_checkout_attempts,
            fixed_checkout_attempts=0,
            checkout_last_error=str(e)[:200],
        )

    try:
        buggy_text = (buggy_repo / source_file).read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        _log(f"[bug fail] {project} bug {bug_id} missing buggy file after {time.time() - bug_start:.1f}s")
        return AstSameFunctionResult(
            project=project,
            bug_id=bug_id,
            source_file=source_file,
            old_defs=frozenset({"<missing_file_buggy>"}),
            new_defs=frozenset({"<missing_file_buggy>"}),
            ok_same_defname=False,
            parse_buggy_ok=False,
            parse_fixed_ok=False,
            total_hunks=changed.total_hunks,
            ignored_hunks=changed.ignored_hunks,
            used_fallback=False,
            fallback_reason="",
            reason="missing_file_buggy",
            buggy_checkout_attempts=buggy_checkout_attempts,
            fixed_checkout_attempts=fixed_checkout_attempts,
            checkout_last_error="",
        )

    try:
        fixed_text = (fixed_repo / source_file).read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        _log(f"[bug fail] {project} bug {bug_id} missing fixed file after {time.time() - bug_start:.1f}s")
        return AstSameFunctionResult(
            project=project,
            bug_id=bug_id,
            source_file=source_file,
            old_defs=frozenset({"<missing_file_fixed>"}),
            new_defs=frozenset({"<missing_file_fixed>"}),
            ok_same_defname=False,
            parse_buggy_ok=False,
            parse_fixed_ok=False,
            total_hunks=changed.total_hunks,
            ignored_hunks=changed.ignored_hunks,
            used_fallback=False,
            fallback_reason="",
            reason="missing_file_fixed",
            buggy_checkout_attempts=buggy_checkout_attempts,
            fixed_checkout_attempts=fixed_checkout_attempts,
            checkout_last_error="",
        )

    parse_buggy_ok = True
    parse_fixed_ok = True

    try:
        buggy_tree = _ast_parse_quiet(buggy_text)
        buggy_spans = collect_def_spans(buggy_tree)
    except SyntaxError:
        parse_buggy_ok = False
        buggy_spans = []

    try:
        fixed_tree = _ast_parse_quiet(fixed_text)
        fixed_spans = collect_def_spans(fixed_tree)
    except SyntaxError:
        parse_fixed_ok = False
        fixed_spans = []

    dup_buggy = duplicate_qualnames(buggy_spans) if parse_buggy_ok else frozenset()
    dup_fixed = duplicate_qualnames(fixed_spans) if parse_fixed_ok else frozenset()

    buggy_qualnames = _span_qualnames(buggy_spans) if parse_buggy_ok else frozenset()
    fixed_qualnames = _span_qualnames(fixed_spans) if parse_fixed_ok else frozenset()

    old_defs = map_lines_to_innermost_defs(changed.old_lines, buggy_spans) if parse_buggy_ok else frozenset({"<parse_error_buggy>"})
    new_defs = map_lines_to_innermost_defs(changed.new_lines, fixed_spans) if parse_fixed_ok else frozenset({"<parse_error_fixed>"})

    used_fallback = False
    fallback_reason = ""

    # fix only adds (or only removes) lines: use the function on the other side
    if old_defs == frozenset({"<none>"}) and len(new_defs) == 1:
        used_fallback = True
        fallback_reason = "insertion_only"
        only_new = next(iter(new_defs))
        if only_new not in {"<none>", "<module>", "<parse_error_buggy>", "<parse_error_fixed>"}:
            old_defs = frozenset({only_new}) if only_new in buggy_qualnames else frozenset({"<missing_in_buggy>"})

    if new_defs == frozenset({"<none>"}) and len(old_defs) == 1:
        used_fallback = True
        fallback_reason = "deletion_only"
        only_old = next(iter(old_defs))
        if only_old not in {"<none>", "<module>", "<parse_error_buggy>", "<parse_error_fixed>"}:
            new_defs = frozenset({only_old}) if only_old in fixed_qualnames else frozenset({"<missing_in_fixed>"})

    ok_same_defname = False
    if parse_buggy_ok and parse_fixed_ok and len(old_defs) == 1 and len(new_defs) == 1:
        old_q = next(iter(old_defs))
        new_q = next(iter(new_defs))
        # a duplicated qualname is ambiguous, reject it
        if old_q == new_q and (not old_q.startswith("<")) and (old_q not in dup_buggy) and (new_q not in dup_fixed):
            ok_same_defname = True

    if ok_same_defname and used_fallback:
        reason = "fallback_used"
    elif ok_same_defname:
        reason = "ok"
    elif not parse_buggy_ok and not parse_fixed_ok:
        reason = "syntax_error_both"
    elif not parse_buggy_ok:
        reason = "syntax_error_buggy"
    elif not parse_fixed_ok:
        reason = "syntax_error_fixed"
    elif len(old_defs) == 1 and len(new_defs) == 1 and (next(iter(old_defs)) in dup_buggy or next(iter(new_defs)) in dup_fixed):
        reason = "duplicate_qualname"
    elif "<missing_in_buggy>" in old_defs:
        reason = "missing_in_buggy"
    elif "<missing_in_fixed>" in new_defs:
        reason = "missing_in_fixed"
    elif old_defs == frozenset({"<none>"}) and new_defs == frozenset({"<none>"}):
        reason = "no_changed_lines"
    elif "<module>" in old_defs or "<module>" in new_defs:
        reason = "module_level_change"
    elif len(old_defs) != 1 or len(new_defs) != 1:
        reason = "multi_or_ambiguous"
    else:
        reason = "qualname_mismatch"

    return AstSameFunctionResult(
        project=project,
        bug_id=bug_id,
        source_file=source_file,
        old_defs=old_defs,
        new_defs=new_defs,
        ok_same_defname=ok_same_defname,
        parse_buggy_ok=parse_buggy_ok,
        parse_fixed_ok=parse_fixed_ok,
        total_hunks=changed.total_hunks,
        ignored_hunks=changed.ignored_hunks,
        used_fallback=used_fallback,
        fallback_reason=fallback_reason,
        reason=reason,
        buggy_checkout_attempts=buggy_checkout_attempts,
        fixed_checkout_attempts=fixed_checkout_attempts,
        checkout_last_error=last_checkout_error,
    )


# -------------------- Function source extraction --------------------


def extract_qualified_function_source(src_text: str, qualname: str) -> str:
    """Source of the one function named `qualname`. Raises if there is none or
    more than one."""

    tree = _ast_parse_quiet(src_text)

    matches: list[tuple[int, int]] = []
    for q, node in iter_qualnamed_function_defs(tree):
        if q != qualname:
            continue
        start = _start_lineno_including_decorators(node)
        end = _end_lineno_fallback(node)
        if isinstance(start, int) and isinstance(end, int):
            matches.append((start, end))

    if not matches:
        raise KeyError(f"Function qualname not found in AST: {qualname}")
    if len(matches) > 1:
        raise KeyError(f"Ambiguous qualname (duplicate definitions): {qualname}")

    start, end = matches[0]
    lines = src_text.splitlines()
    snippet = "\n".join(lines[start - 1 : end])

    if MAX_FUNC_CHARS is not None and len(snippet) > MAX_FUNC_CHARS:
        snippet = snippet[:MAX_FUNC_CHARS] + "\n...<TRUNCATED>..."
    return snippet


def qualified_function_body_span(src_text: str, qualname: str) -> tuple[int, int]:
    """1-based inclusive body lines of the function, without the def line."""

    tree = _ast_parse_quiet(src_text)

    matches: list[tuple[int, int]] = []
    for q, node in iter_qualnamed_function_defs(tree):
        if q != qualname:
            continue
        start = _body_start_lineno(node)
        end = _end_lineno_fallback(node)
        if isinstance(start, int) and isinstance(end, int):
            matches.append((start, end))

    if not matches:
        raise KeyError(f"Function qualname not found in AST: {qualname}")
    if len(matches) > 1:
        raise KeyError(f"Ambiguous qualname (duplicate definitions): {qualname}")

    return matches[0]


def revision_function_source(project: str, bug_id: int, version: int, source_file: str, qualname: str, *, base_work_dir: Path) -> str:
    repo, _ = bugsinpy_checkout_quiet(project, bug_id, version, base_work_dir=base_work_dir)
    txt = (repo / source_file).read_text(encoding="utf-8", errors="replace")
    return extract_qualified_function_source(txt, qualname)


def revision_source_text(project: str, bug_id: int, version: int, source_file: str, *, base_work_dir: Path) -> str:
    repo, _ = bugsinpy_checkout_quiet(project, bug_id, version, base_work_dir=base_work_dir)
    return (repo / source_file).read_text(encoding="utf-8", errors="replace")


# -------------------- Run + export --------------------

base_work_dir = BUGSINPY_WORKDIR
base_work_dir.mkdir(parents=True, exist_ok=True)

limit = len(candidates) if N is None else min(N, len(candidates))

results: list[AstSameFunctionResult] = []
enriched_rows: list[dict[str, str]] = []
enriched_contexts: list[dict[str, object]] = []
audit_rows: list[dict[str, str]] = []
reason_counts = Counter()

start = time.time()
for idx, c in enumerate(candidates[:limit], start=1):
    _log(f"[candidate {idx}/{limit}] {c.project} bug {c.bug_id}")
    try:
        r = ast_same_function_for_bug(c.project, c.bug_id, c.source_file, base_work_dir=base_work_dir)
        results.append(r)
        reason_counts[r.reason] += 1

        enriched_ok = False
        enrich_error = ""
        enrich_error_detail = ""

        if r.ok_same_defname:
            if EXCLUDE_FALLBACK_FROM_EXPORT and r.used_fallback:
                enrich_error = "fallback_used"
            else:
                qual = next(iter(r.old_defs))
                if qual.startswith("<"):
                    enrich_error = "invalid_qualname"
                else:
                    try:
                        enrich_start = time.time()
                        _log(f"  [extract start] {c.project} bug {c.bug_id} function {qual}")
                        buggy_source = revision_source_text(c.project, int(c.bug_id), 0, c.source_file, base_work_dir=base_work_dir)
                        fixed_source = revision_source_text(c.project, int(c.bug_id), 1, c.source_file, base_work_dir=base_work_dir)
                        buggy_fn = extract_qualified_function_source(buggy_source, qual)
                        fixed_fn = extract_qualified_function_source(fixed_source, qual)
                        buggy_start_line, buggy_end_line = qualified_function_body_span(buggy_source, qual)
                        fixed_start_line, fixed_end_line = qualified_function_body_span(fixed_source, qual)
                    except (KeyError, FileNotFoundError, RuntimeError, SyntaxError) as e:
                        enrich_error = type(e).__name__
                        enrich_error_detail = str(e)[:200]
                    else:
                        _log(f"  [extract done] {c.project} bug {c.bug_id} in {time.time() - enrich_start:.1f}s")
                        if SKIP_IDENTICAL_EXTRACTED_FUNCTIONS and buggy_fn == fixed_fn:
                            enrich_error = "identical_extracted_text"
                        else:
                            enriched_rows.append(
                                {
                                    "project": c.project,
                                    "bug_id": c.bug_id,
                                    "source_file": c.source_file,
                                    "function": qual,
                                    "buggy_function": buggy_fn,
                                    "fixed_function": fixed_fn,
                                    "buggy_start_line": buggy_start_line,
                                    "buggy_end_line": buggy_end_line,
                                    "fixed_start_line": fixed_start_line,
                                    "fixed_end_line": fixed_end_line,
                                    "buggy_commit_id": c.buggy_commit_id,
                                    "fixed_commit_id": c.fixed_commit_id,
                                    "buggy_repro_result": c.buggy_repro_result,
                                    "fixed_repro_result": c.fixed_repro_result,
                                    "repro_ok": str(c.repro_ok),
                                    "repro_reason": c.repro_reason,
                                    "used_fallback": str(r.used_fallback),
                                    "fallback_reason": r.fallback_reason,
                                    **leakage_fields(buggy_fn, fixed_fn),
                                }
                            )
                            buggy_context, buggy_context_metadata = build_minimal_context(buggy_source, qual)
                            fixed_context, fixed_context_metadata = build_minimal_context(fixed_source, qual)
                            module_import_path = module_import_path_from_source_file(c.source_file)
                            import_path = f"{module_import_path}.{qual}" if module_import_path else qual
                            enriched_contexts.append(
                                {
                                    "module_path": c.source_file,
                                    "module_import_path": module_import_path,
                                    "import_path": import_path,
                                    "buggy_minimal_context": buggy_context,
                                    "fixed_minimal_context": fixed_context,
                                    "context_metadata": {
                                        "buggy": buggy_context_metadata,
                                        "fixed": fixed_context_metadata,
                                    },
                                }
                            )
                            enriched_ok = True

        audit_rows.append(
            {
                "project": c.project,
                "bug_id": c.bug_id,
                "source_file": c.source_file,
                "buggy_commit_id": c.buggy_commit_id,
                "fixed_commit_id": c.fixed_commit_id,
                "buggy_repro_result": c.buggy_repro_result,
                "fixed_repro_result": c.fixed_repro_result,
                "repro_ok": str(c.repro_ok),
                "repro_reason": c.repro_reason,
                "reason": r.reason,
                "ok_same_defname": str(r.ok_same_defname),
                "enriched": str(enriched_ok),
                "enrich_error": enrich_error,
                "enrich_error_detail": enrich_error_detail,
                "old_defs": "|".join(sorted(r.old_defs)),
                "new_defs": "|".join(sorted(r.new_defs)),
                "parse_buggy_ok": str(r.parse_buggy_ok),
                "parse_fixed_ok": str(r.parse_fixed_ok),
                "total_hunks": str(r.total_hunks),
                "ignored_hunks": str(r.ignored_hunks),
                "used_fallback": str(r.used_fallback),
                "fallback_reason": r.fallback_reason,
                "buggy_checkout_attempts": str(r.buggy_checkout_attempts),
                "fixed_checkout_attempts": str(r.fixed_checkout_attempts),
                "checkout_last_error": r.checkout_last_error,
            }
        )
    finally:
        cleanup_bug_checkouts(c.project, c.bug_id, base_work_dir=base_work_dir)

    if idx % 10 == 0 or idx == limit:
        elapsed = time.time() - start
        rate = idx / elapsed if elapsed > 0 else 0.0
        print(f"Progress: {idx}/{limit} ({rate:.2f} bugs/sec)")


print("\nAST run summary")
print("  analyzed:", limit)
print("  ok_same_defname:", sum(1 for r in results if r.ok_same_defname))
print("  enriched rows:", len(enriched_rows))

fallback_counts = Counter(
    r.get("fallback_reason", "") or "<unknown>"
    for r in enriched_rows
    if r.get("used_fallback") == "True"
)
fallback_total = sum(fallback_counts.values())
normal_total = len(enriched_rows) - fallback_total
print("\nFinal enriched dataset fallback summary")
print("  normal same-function rows:", normal_total)
print("  fallback rows:", fallback_total)
for reason, count in fallback_counts.most_common():
    print(f"    {reason}: {count}")

print("\nReason breakdown (analyzed candidates):")
for k, v in reason_counts.most_common():
    print(f"  {k}: {v}")


def _write_csv(filename: str, rows: list[dict[str, str]], fieldnames: list[str]) -> Path:
    out_path = OUTPUT_DIR / filename
    try:
        with out_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
    except Exception as exc:
        raise RuntimeError(f"Could not write {out_path}: {exc}")
    return out_path


def _write_jsonl(filename: str, rows: list[dict[str, object]]) -> Path:
    out_path = OUTPUT_DIR / filename
    try:
        with out_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False))
                f.write("\n")
    except Exception as exc:
        raise RuntimeError(f"Could not write {out_path}: {exc}")
    return out_path


def _to_jsonl_row(row: dict[str, str], context: dict[str, object]) -> dict[str, object]:
    return {
        **row,
        **context,
        "repro_ok": row.get("repro_ok") == "True",
        "used_fallback": row.get("used_fallback") == "True",
    }


prefilter_audit_written = _write_csv(
    PREFILTER_AUDIT_MANIFEST_NAME,
    prefilter_rows,
    [
        "project",
        "bug_id",
        "source_file",
        "buggy_commit_id",
        "fixed_commit_id",
        "buggy_repro_result",
        "fixed_repro_result",
        "repro_ok",
        "repro_reason",
        "kept",
    ],
)

base_rows = [
    {
        "project": r["project"],
        "bug_id": r["bug_id"],
        "source_file": r["source_file"],
        "function": r["function"],
        "buggy_commit_id": r["buggy_commit_id"],
        "fixed_commit_id": r["fixed_commit_id"],
        "buggy_repro_result": r["buggy_repro_result"],
        "fixed_repro_result": r["fixed_repro_result"],
        "repro_ok": r["repro_ok"],
        "repro_reason": r["repro_reason"],
        "used_fallback": r["used_fallback"],
        "fallback_reason": r["fallback_reason"],
    }
    for r in enriched_rows
]

base_written = _write_csv(
    BASE_MANIFEST_NAME,
    base_rows,
    [
        "project",
        "bug_id",
        "source_file",
        "function",
        "buggy_commit_id",
        "fixed_commit_id",
        "buggy_repro_result",
        "fixed_repro_result",
        "repro_ok",
        "repro_reason",
        "used_fallback",
        "fallback_reason",
    ],
)

enriched_written = _write_csv(
    ENRICHED_MANIFEST_NAME,
    enriched_rows,
    [
        "project",
        "bug_id",
        "source_file",
        "function",
        "buggy_function",
        "fixed_function",
        "buggy_start_line",
        "buggy_end_line",
        "fixed_start_line",
        "fixed_end_line",
        "buggy_commit_id",
        "fixed_commit_id",
        "buggy_repro_result",
        "fixed_repro_result",
        "repro_ok",
        "repro_reason",
        "used_fallback",
        "fallback_reason",
        "n_comments_removed",
        "removed_comments",
        "docstring_changed",
        "fixed_function_prompt",
    ],
)

enriched_jsonl_written = _write_jsonl(
    ENRICHED_JSONL_MANIFEST_NAME,
    [_to_jsonl_row(r, ctx) for r, ctx in zip(enriched_rows, enriched_contexts)],
)

print("\nWrote base manifest:", base_written)
print("Wrote enriched manifest:", enriched_written)
print("Wrote enriched JSONL manifest:", enriched_jsonl_written)
print("Wrote prefilter audit manifest:", prefilter_audit_written)
print(
    "Enriched columns: project, bug_id, source_file, function, buggy_function, fixed_function, buggy_commit_id, fixed_commit_id, buggy_repro_result, fixed_repro_result, repro_ok, repro_reason, used_fallback, fallback_reason"
)
print(
    "JSONL-only context columns: module_path, module_import_path, import_path, buggy_minimal_context, fixed_minimal_context, context_metadata"
)

if EXPORT_AUDIT_CSV:
    audit_written = _write_csv(
        AUDIT_MANIFEST_NAME,
        audit_rows,
        [
            "project",
            "bug_id",
            "source_file",
            "buggy_commit_id",
            "fixed_commit_id",
            "buggy_repro_result",
            "fixed_repro_result",
            "repro_ok",
            "repro_reason",
            "reason",
            "ok_same_defname",
            "enriched",
            "enrich_error",
            "enrich_error_detail",
            "old_defs",
            "new_defs",
            "parse_buggy_ok",
            "parse_fixed_ok",
            "total_hunks",
            "ignored_hunks",
            "used_fallback",
            "fallback_reason",
            "buggy_checkout_attempts",
            "fixed_checkout_attempts",
            "checkout_last_error",
        ],
    )
    print("Wrote audit manifest:", audit_written)

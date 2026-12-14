# Checks out the buggy and fixed version of every bug, compiles its conda env
# and writes fixtures/index.json. Runs in the BugsInPy image.
#
# The env name follows bugsinpy-compile: md5(python_version + "\n" + requirements).
# bugsinpy-compile does not create the env, so we create it first, like
# bugsinpy-testall does. Bugs already in index.json are skipped; failures go to
# failures.json.

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

BUGSINPY = Path("/home/user/BugsInPy")
CONDA_SH = "/opt/conda/etc/profile.d/conda.sh"
# mutmut 2.1.0 installs on all the bugs' Python versions (3.6 to 3.8).
# pytest-mock goes into every env so all bugs have the same plugins.
EVAL_DEPS = ["coverage", "mutmut==2.1.0", "pytest-mock"]


def sh(cmd: str, timeout: float = 1800) -> subprocess.CompletedProcess:
    cmd = f"export PATH={BUGSINPY}/framework/bin:$PATH; {cmd}"
    return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)


def bug_python_version(bug_info: Path) -> str | None:
    m = re.search(r'python_version="([^"]+)"', bug_info.read_text(encoding="utf-8"))
    return m.group(1) if m else None


def source_root(source_file: str, module_path: str) -> str | None:
    """Directory to put on PYTHONPATH so tests import the checkout and not the
    installed copy ('' = checkout root, 'lib' for ansible)."""
    for tail in (module_path.replace(".", "/") + ".py",
                 module_path.replace(".", "/") + "/__init__.py"):
        if source_file.endswith(tail):
            return source_file[: -len(tail)].rstrip("/")
    return None


def env_name(python_version: str, requirements: Path) -> str:
    """Same hash as bugsinpy-compile."""
    payload = python_version + "\n" + requirements.read_text(encoding="utf-8")
    return hashlib.md5(payload.encode()).hexdigest()


def checkout(project: str, bug_id: str, version: int, dest: Path, timeout: float) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = sh(f"bugsinpy-checkout -p {project} -i {bug_id} -v {version} -w {dest}", timeout)
    # checkout nests the repo under <work_dir>/<project>
    return (dest / project).exists() or r.returncode == 0


def build_bug(project: str, bug_id: str, row: dict, fixtures: Path, timeout: float) -> dict:
    base = fixtures / project / bug_id
    paths = {}
    for version, label in ((0, "buggy"), (1, "fixed")):
        work = base / label
        if not (work / project).exists() and not checkout(project, bug_id, version, work, timeout):
            return {"error": f"checkout {label} failed"}
        paths[label] = str(work / project)

    checkout_dir = Path(paths["fixed"])
    info, reqs = checkout_dir / "bugsinpy_bug.info", checkout_dir / "bugsinpy_requirements.txt"
    if not info.exists() or not reqs.exists():
        return {"error": "checkout missing bugsinpy_bug.info/requirements"}

    pyver = bug_python_version(info)
    if not pyver:
        return {"error": "no python_version in bug.info"}

    # clean requirements the same way bugsinpy-compile does before hashing
    sh(f"sed -i -e '/^\\s*#.*$/d' -e '/^\\s*$/d' {reqs} && dos2unix {reqs} &>/dev/null")
    env = env_name(pyver, reqs)

    exists = sh(f". {CONDA_SH} && conda env list | grep -q '^{env} ' && echo yes || echo no").stdout.strip()
    if exists != "yes":
        r = sh(f". {CONDA_SH} && conda create -n {env} -y python={pyver} pytest", timeout)
        if r.returncode != 0:
            return {"error": f"conda create failed: {r.stderr.strip()[-200:]}"}

    # Compile from inside the checkout (bugsinpy_setup.sh uses relative paths).
    # Fixed goes last so the env holds the fixed build.
    for label in ("buggy", "fixed"):
        r = sh(f"cd {paths[label]} && . {CONDA_SH} && conda activate {env} "
               f"&& bugsinpy-compile -w {paths[label]}", timeout)
        if r.returncode != 0:
            return {"error": f"compile {label} failed: {(r.stderr or r.stdout).strip()[-200:]}"}

    importable = sh(f"cd {paths['fixed']} && . {CONDA_SH} && conda activate {env} "
                    f"&& python -c 'import {project.replace('-', '_')}' 2>&1 | tail -1", 120).stdout.strip()
    if "ModuleNotFoundError" in importable:
        return {"error": f"package not importable after compile: {importable[:150]}"}

    # Install the tools one by one; a failed install does not drop the bug,
    # run_evaluation skips whatever tool is missing.
    for dep in EVAL_DEPS:
        sh(f". {CONDA_SH} && conda activate {env} && pip install {dep}", timeout)
        # mutmut 2.1.0 does not build with packaging 20.x, which many bugs pin
        if dep.startswith("mutmut") and \
                sh(f". {CONDA_SH} && conda activate {env} && python -c 'import mutmut'").returncode != 0:
            sh(f". {CONDA_SH} && conda activate {env} && pip install 'packaging>=21'", timeout)
            sh(f". {CONDA_SH} && conda activate {env} && pip install {dep}", timeout)
    tools = {
        name: sh(f". {CONDA_SH} && conda activate {env} && python -c 'import {name}'").returncode == 0
        for name in ("coverage", "mutmut", "pytest_mock")
    }

    module_path = row.get("module_import_path") or ""
    if not module_path:
        return {"error": "row has no module_import_path (use the .jsonl manifest, not .csv)"}
    root = source_root(row["source_file"], module_path)
    if root is None:
        return {"error": f"cannot derive source root from {row['source_file']} / {module_path}"}

    return {"buggy": paths["buggy"], "fixed": paths["fixed"], "env": env, "python": pyver,
            "tools": tools,
            "pythonpath": str(Path(paths["fixed"]) / root) if root else paths["fixed"],
            "buggy_pythonpath": str(Path(paths["buggy"]) / root) if root else paths["buggy"],
            "source_root": root}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path, help="...manifest_with_code.jsonl")
    p.add_argument("--fixtures", required=True, type=Path)
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--limit", type=int, help="only the first N bugs (smoke run)")
    p.add_argument("--bugs", nargs="+", help="only these bugs, as project/bug_id")
    args = p.parse_args()

    # needs the .jsonl manifest (module_import_path is not in the .csv)
    bugs = [json.loads(l) for l in args.manifest.open(encoding="utf-8")]
    if args.bugs:
        want = set(args.bugs)
        bugs = [r for r in bugs if f"{r['project']}/{r['bug_id']}" in want]
    if args.limit:
        bugs = bugs[: args.limit]

    args.fixtures.mkdir(parents=True, exist_ok=True)
    index_path = args.fixtures / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    failures_path = args.fixtures / "failures.json"
    failures = json.loads(failures_path.read_text()) if failures_path.exists() else {}

    for i, row in enumerate(bugs, 1):
        project, bug_id = row["project"], row["bug_id"]
        key = f"{project}/{bug_id}"
        if key in index:
            print(f"[{i}/{len(bugs)}] {key}: already built", flush=True)
            continue
        result = build_bug(project, bug_id, row, args.fixtures, args.timeout)
        if "error" in result:
            failures[key] = result["error"]
            failures_path.write_text(json.dumps(failures, indent=2))
            print(f"[{i}/{len(bugs)}] {key}: FAILED - {result['error']}", flush=True)
        else:
            index[key] = result
            index_path.write_text(json.dumps(index, indent=2))
            if failures.pop(key, None) is not None:
                failures_path.write_text(json.dumps(failures, indent=2))
            missing = [t for t, ok in result["tools"].items() if not ok]
            note = f", NO {'/'.join(missing)}" if missing else ""
            print(f"[{i}/{len(bugs)}] {key}: ok (env {result['env'][:8]}, py {result['python']}{note})", flush=True)

    print(f"\nbuilt {len(index)}/{len(bugs)} bugs; {len(failures)} failed -> {failures_path}")
    print(f"index: {index_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

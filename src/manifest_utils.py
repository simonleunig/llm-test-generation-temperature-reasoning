import csv
from pathlib import Path
from typing import Dict


def lookup_manifest_row(manifest_path: Path, project: str, bug_id: str) -> Dict[str, str]:
    with manifest_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["project"] == project and row["bug_id"] == bug_id:
                return row
    raise KeyError(f"No manifest row for project={project!r} bug_id={bug_id!r} in {manifest_path}")

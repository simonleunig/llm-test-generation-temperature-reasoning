import json
from pathlib import Path


def write_result_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_result_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))

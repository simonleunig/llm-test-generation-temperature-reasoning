# Writes an OpenAI batch output into results/, in the same leaf format as
# sync_runner. Input and output lines are matched on custom_id.

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from make_openai_batch import parse_custom_id
from paths import leaf_dir
from results_io import write_result_json
from sync_runner import extract_test_code


def load_requests(input_path: Path) -> dict[str, dict]:
    out = {}
    for raw in input_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        o = json.loads(raw)
        out[o["custom_id"]] = {"line": raw, "body": o["body"]}
    return out


def write_leaf(leaf: Path, req_line: str, resp_raw: str, messages: list) -> None:
    leaf.mkdir(parents=True, exist_ok=True)
    (leaf / "request.txt").write_text(req_line + "\n", encoding="utf-8")
    (leaf / "response_raw.txt").write_text(resp_raw, encoding="utf-8")
    blocks = [f"===== message[{i}] role={m.get('role', '?')} =====\n{m.get('content', '')}"
              for i, m in enumerate(messages)]
    (leaf / "prompt.txt").write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, type=Path, help="the batch INPUT .jsonl (has request bodies)")
    p.add_argument("--output", required=True, type=Path, help="the batch OUTPUT .jsonl from OpenAI")
    p.add_argument("--results-root", required=True, type=Path)
    p.add_argument("--display", default="GPT-5.6 Luna", help="llm_display_name for metadata")
    args = p.parse_args()

    requests = load_requests(args.input)
    counts = {"ok": 0, "truncated": 0, "no_code": 0, "error": 0, "skip": 0, "no_request": 0}

    for raw in args.output.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        out = json.loads(raw)
        cid = out["custom_id"]
        leaf_key = parse_custom_id(cid)
        leaf = leaf_dir(args.results_root, leaf_key)
        meta_path = leaf / "metadata.json"
        # skip only finished leaves, so a re-requested answer can replace a failed one
        if (meta_path.exists() and "error" not in json.loads(meta_path.read_text())
                and (leaf / "test_generated.py").exists()):
            counts["skip"] += 1
            continue

        req = requests.get(cid)
        if req is None:
            counts["no_request"] += 1
            continue
        req_body = req["body"]
        messages = req_body["messages"]
        params = {k: v for k, v in req_body.items() if k not in ("model", "messages")}

        resp = out.get("response") or {}
        api_err = out.get("error") or (resp.get("status_code") != 200)
        if api_err:
            write_leaf(leaf, req["line"], raw, messages)
            write_result_json(meta_path, {
                "leaf": asdict(leaf_key), "model_id": req_body.get("model"),
                "llm_display_name": args.display, "template_name": leaf_key.template,
                "params": params, "messages": messages,
                "error": json.dumps(out.get("error") or {"status_code": resp.get("status_code")}),
                "source": "openai_batch",
            })
            counts["error"] += 1
            continue

        body = resp["body"]
        choice = body["choices"][0]
        content = choice["message"].get("content") or ""
        finish = choice.get("finish_reason")
        code, had_think = extract_test_code(content, allow_unclosed=finish == "stop")

        write_leaf(leaf, req["line"], raw, messages)
        write_result_json(meta_path, {
            "leaf": asdict(leaf_key),
            "model_id": body.get("model"),
            "llm_display_name": args.display,
            "template_name": leaf_key.template,
            "temperature": req_body.get("temperature"),
            "seed": req_body.get("seed"),
            "params": params,
            "messages": messages,
            "response_text": content,
            "reasoning_content": choice["message"].get("reasoning_content"),
            "finish_reason": finish,
            "usage": body.get("usage"),
            "had_think_block": had_think,
            "code_extracted": code is not None,
            "request_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(body.get("created", 0))),
            "source": "openai_batch",
        })
        if code is not None:
            (leaf / "test_generated.py").write_text(code + "\n", encoding="utf-8")
            counts["ok" if finish != "length" else "truncated"] += 1
        else:
            counts["no_code"] += 1

    print(f"ingested: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

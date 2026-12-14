# Writes an OpenAI Batch API input file for one GPT model, with the same prompts
# as the Nebius runs. Upload it to OpenAI yourself, then load the output with
# ingest_openai_batch.py.
#
# custom_id is the leaf: <llm>___<template>___<project>___<bug_id>___<temp>___<gen>

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from grid import GENERATIONS, TEMPERATURES, ModelSpec, TemplateSpec, expand_grid
from paths import LeafKey
from render_messages import make_renderer

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
CUSTOM_ID_SEP = "___"
# OpenAI limits per batch file
MAX_REQUESTS_PER_FILE = 50_000
MAX_FILE_BYTES = 200 * 1024 * 1024
ENDPOINT_URL = {"responses": "/v1/responses", "chat": "/v1/chat/completions"}


def make_custom_id(leaf: LeafKey) -> str:
    return CUSTOM_ID_SEP.join([
        leaf.llm, leaf.template, leaf.project, str(leaf.bug_id),
        leaf.temperature, str(leaf.generation),
    ])


def parse_custom_id(custom_id: str) -> LeafKey:
    llm, template, project, bug_id, temperature, generation = custom_id.split(CUSTOM_ID_SEP)
    return LeafKey(llm, template, project, bug_id, temperature, int(generation))


def openai_body(model_id: str, messages: list, params: dict, endpoint: str,
                effort: str, max_output_tokens: int) -> dict:
    """Build the OpenAI request body. The study used the chat endpoint."""
    if endpoint == "responses":
        system = next((m["content"] for m in messages if m["role"] == "system"), None)
        user_msgs = [m for m in messages if m["role"] != "system"]
        body: dict = {"model": model_id}
        if system is not None:
            body["instructions"] = system
        body["input"] = user_msgs[0]["content"] if len(user_msgs) == 1 else user_msgs
        body["reasoning"] = {"effort": effort}
        if params.get("temperature") is not None:
            body["temperature"] = params["temperature"]
        if params.get("top_p") is not None:
            body["top_p"] = params["top_p"]
        body["max_output_tokens"] = max_output_tokens
        return body

    # Sampling params are only accepted with reasoning off. With reasoning on,
    # send just the effort, the cap and the seed.
    body = {"model": model_id, "messages": messages, "reasoning_effort": effort}
    if effort == "none":
        for k, v in params.items():
            if k == "max_tokens":
                continue
            body[k] = v
    elif params.get("seed") is not None:
        body["seed"] = params["seed"]
    body["max_completion_tokens"] = max_output_tokens
    return body


def batch_line(custom_id: str, url: str, body: dict) -> str:
    return json.dumps({"custom_id": custom_id, "method": "POST", "url": url, "body": body},
                      ensure_ascii=False)


def write_files(lines: list[str], out: Path, max_requests: int, max_bytes: int) -> list[Path]:
    """Split into out.partNNN.jsonl only if a file would exceed OpenAI's limits."""
    chunks: list[list[str]] = [[]]
    cur_bytes = 0
    for ln in lines:
        b = len(ln.encode()) + 1
        if chunks[-1] and (len(chunks[-1]) >= max_requests or cur_bytes + b > max_bytes):
            chunks.append([])
            cur_bytes = 0
        chunks[-1].append(ln)
        cur_bytes += b
    out.parent.mkdir(parents=True, exist_ok=True)
    if len(chunks) == 1:
        out.write_text("\n".join(chunks[0]) + "\n", encoding="utf-8")
        return [out]
    written = []
    for i, chunk in enumerate(chunks, 1):
        p = out.with_name(f"{out.stem}.part{i:03d}{out.suffix}")
        p.write_text("\n".join(chunk) + "\n", encoding="utf-8")
        written.append(p)
    return written


def add_recovery(lines: list, seen: set, url: str, recover_output: Path,
                 recover_input: Path, max_output_tokens: int) -> int:
    """Re-request truncated (finish_reason=length) answers from an earlier batch
    with a higher token cap."""
    reqs = {}
    for raw in recover_input.read_text(encoding="utf-8").splitlines():
        if raw.strip():
            o = json.loads(raw)
            reqs[o["custom_id"]] = o["body"]
    n = 0
    for raw in recover_output.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        o = json.loads(raw)
        choices = ((o.get("response") or {}).get("body") or {}).get("choices") or [{}]
        if choices[0].get("finish_reason") != "length":
            continue
        cid = o["custom_id"]
        if cid in seen:
            continue
        body = dict(reqs[cid])
        body.pop("max_tokens", None)
        body["max_completion_tokens"] = max_output_tokens
        lines.append(batch_line(cid, url, body))
        seen.add(cid)
        n += 1
    return n


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="batch .jsonl to upload")
    p.add_argument("--model-id", default="gpt-5.6-luna", help="OpenAI model name")
    p.add_argument("--slug", default=None,
                   help="results folder name (default: model id)")
    p.add_argument("--display", default=None, help="display name")
    p.add_argument("--template", default="context", help="prompt template")
    p.add_argument("--fixtures", type=Path,
                   help="fixtures/index.json, only generate for those bugs")
    p.add_argument("--endpoint", choices=["responses", "chat"], default="chat",
                   help="batch endpoint")
    p.add_argument("--efforts", nargs="+", default=["none"],
                   help="reasoning efforts, one folder each")
    p.add_argument("--max-output-tokens", type=int, default=65536,
                   help="output token cap")
    p.add_argument("--temperatures", nargs="+", default=TEMPERATURES,
                   help="temperatures")
    p.add_argument("--generations", nargs="+", type=int, default=GENERATIONS)
    p.add_argument("--bugs", nargs="+", help="only these bugs, e.g. httpie/4")
    p.add_argument("--recover-output", type=Path,
                   help="earlier batch output, re-request answers cut off at the cap")
    p.add_argument("--recover-input", type=Path,
                   help="input of that batch")
    p.add_argument("--skip-completed", nargs="+", type=Path, default=[],
                   help="earlier outputs, skip finished requests")
    args = p.parse_args()

    completed: set = set()
    for path in args.skip_completed:
        for raw in path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            o = json.loads(raw)
            resp = o.get("response") or {}
            ch = (resp.get("body") or {}).get("choices") or [{}]
            if resp.get("status_code") == 200 and ch[0].get("finish_reason") == "stop":
                completed.add(o["custom_id"])
    if completed:
        print(f"skip-completed: {len(completed)} custom_ids already done, omitting them")

    rows = [json.loads(l) for l in args.manifest.open(encoding="utf-8")]
    if args.fixtures:
        evaluable = set(json.loads(args.fixtures.read_text(encoding="utf-8")))
        before = len(rows)
        rows = [r for r in rows if f"{r['project']}/{r['bug_id']}" in evaluable]
        print(f"fixtures filter: {len(rows)}/{before} bugs are evaluable")
    if args.bugs:
        want = set(args.bugs)
        rows = [r for r in rows if f"{r['project']}/{r['bug_id']}" in want]
        missing = want - {f"{r['project']}/{r['bug_id']}" for r in rows}
        if missing:
            print(f"ERROR: bugs not in manifest: {sorted(missing)}", file=sys.stderr)
            return 1

    base_slug = args.slug or args.model_id
    template = TemplateSpec(args.template, args.template)
    renderer = make_renderer({template.slug: TEMPLATE_DIR / f"{template.slug}.txt"})
    url = ENDPOINT_URL[args.endpoint]

    lines, seen = [], set()
    per_effort = {}
    for effort in args.efforts:
        slug = base_slug if effort == "none" else f"{base_slug}-{effort}"
        model = ModelSpec(slug, args.model_id, args.display or slug)
        records = expand_grid([model], [template], rows, renderer,
                              temperatures=args.temperatures, generations=args.generations)
        for r in records:
            cid = make_custom_id(r.leaf)
            if cid in completed:
                continue
            if cid in seen:
                print(f"ERROR: duplicate custom_id {cid!r}", file=sys.stderr)
                return 1
            seen.add(cid)
            if len(cid) > 64:
                print(f"ERROR: custom_id exceeds 64 chars ({len(cid)}): {cid!r}", file=sys.stderr)
                return 1
            assert parse_custom_id(cid) == r.leaf, "custom_id must round-trip to its leaf"
            body = openai_body(model.model_id, r.messages, r.params, args.endpoint,
                               effort, args.max_output_tokens)
            lines.append(batch_line(cid, url, body))
        per_effort[slug] = len(records)

    n_recovered = 0
    if args.recover_output:
        if not args.recover_input:
            print("ERROR: --recover-output needs --recover-input", file=sys.stderr)
            return 1
        n_recovered = add_recovery(lines, seen, url, args.recover_output,
                                   args.recover_input, args.max_output_tokens)

    files = write_files(lines, args.out, MAX_REQUESTS_PER_FILE, MAX_FILE_BYTES)

    print(f"\nendpoint: {url}   max_output_tokens: {args.max_output_tokens}")
    for slug, n in per_effort.items():
        print(f"  {slug:22s} {n} requests")
    if n_recovered:
        print(f"  recovered (finish=length) {n_recovered} requests at {args.max_output_tokens} cap")
    print(f"  TOTAL: {len(lines)} requests")
    for f in files:
        print(f"  wrote {f}  ({f.stat().st_size/1e6:.1f} MB)")
    print(f"\nsample line:\n{lines[0][:320]}...")
    print(f"Upload to OpenAI (purpose=batch), create the batch on {url}, window 24h.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

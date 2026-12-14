# Generates tests for every model in --models over the grid (Nebius).
# --dry-run prints the request count and one prompt without sending anything.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from grid import GENERATIONS, TEMPERATURES, ModelSpec, TemplateSpec, expand_grid
from render_messages import make_renderer
from sync_runner import run_all

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"


def load_models(path: Path) -> list[ModelSpec]:
    return [ModelSpec(m["slug"], m["model_id"], m["display"], m.get("rpm"), m.get("tpm"),
                      m.get("extra_params"), m.get("bare_params", False))
            for m in json.loads(path.read_text())]


# rough averages from a Llama pilot, only for the quota estimate
MEAN_TOKENS_PER_REQUEST = 1900
MEAN_LATENCY_S = 54.0


def report_quota(models: list[ModelSpec], concurrency: int) -> None:
    """Print the expected requests/tokens per minute against each model's quota."""
    projected_rpm = concurrency * 60 / MEAN_LATENCY_S
    projected_tpm = projected_rpm * MEAN_TOKENS_PER_REQUEST
    print(f"quota @ concurrency={concurrency}: ~{projected_rpm:.0f} req/min, "
          f"~{projected_tpm:,.0f} tok/min (projected from {MEAN_LATENCY_S:.0f}s mean latency)")
    for m in models:
        if m.rpm is None and m.tpm is None:
            print(f"  {m.slug:16s} no rpm/tpm in config, quota not checked")
            continue
        bits = []
        if m.rpm:
            bits.append(f"{100*projected_rpm/m.rpm:.0f}% of {m.rpm} RPM")
        if m.tpm:
            bits.append(f"{100*projected_tpm/m.tpm:.0f}% of {m.tpm:,} TPM")
        over = (m.rpm and projected_rpm > m.rpm) or (m.tpm and projected_tpm > m.tpm)
        print(f"  {m.slug:16s} {' | '.join(bits)}{'   <-- OVER QUOTA, expect 429s' if over else ''}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path, help="manifest .jsonl")
    p.add_argument("--models", required=True, type=Path, help="model config (JSON)")
    p.add_argument("--results-root", required=True, type=Path)
    p.add_argument("--templates", nargs="+", default=["minimal", "context"],
                   help="prompt templates")
    p.add_argument("--temperatures", nargs="+", default=TEMPERATURES)
    p.add_argument("--generations", nargs="+", type=int, default=GENERATIONS)
    p.add_argument("--fixtures", type=Path,
                   help="fixtures/index.json, only generate for those bugs")
    p.add_argument("--limit-bugs", type=int, help="only the first N bugs")
    p.add_argument("--bugs", nargs="+", help="only these bugs, e.g. httpie/4")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--request-timeout", type=float, default=300,
                   help="seconds per request")
    p.add_argument("--max-tokens", type=int,
                   help="override max_tokens")
    p.add_argument("--dry-run", action="store_true", help="send nothing")
    args = p.parse_args()

    rows = [json.loads(l) for l in args.manifest.open(encoding="utf-8")]
    if args.fixtures:
        evaluable = set(json.loads(args.fixtures.read_text(encoding="utf-8")))
        before = len(rows)
        rows = [r for r in rows if f"{r['project']}/{r['bug_id']}" in evaluable]
        print(f"fixtures filter: {len(rows)}/{before} bugs are evaluable "
              f"({before - len(rows)} skipped - no usable fixture)")
    if args.bugs:
        want = set(args.bugs)
        rows = [r for r in rows if f"{r['project']}/{r['bug_id']}" in want]
        missing = want - {f"{r['project']}/{r['bug_id']}" for r in rows}
        if missing:
            print(f"ERROR: bugs not in manifest: {sorted(missing)}", file=sys.stderr)
            return 1
    if args.limit_bugs:
        rows = rows[: args.limit_bugs]
    models = load_models(args.models)
    templates = [TemplateSpec(s, s) for s in args.templates]
    renderer = make_renderer({t.slug: TEMPLATE_DIR / f"{t.slug}.txt" for t in templates})

    records = expand_grid(models, templates, rows, renderer,
                          temperatures=args.temperatures, generations=args.generations)
    if args.max_tokens:
        for r in records:
            r.params["max_tokens"] = args.max_tokens

    print(f"grid: {len(models)} models x {len(templates)} templates x {len(rows)} bugs "
          f"x {len(args.temperatures)} temps x {len(args.generations)} gens = {len(records)} requests")
    report_quota(models, args.concurrency)
    if args.dry_run:
        sample = records[0]
        print(f"\nsample leaf : {sample.leaf}")
        print(f"sample model: {sample.model.model_id}  params={sample.params}")
        print(f"\nprompt (first 400 chars of user message):\n{sample.messages[1]['content'][:400]}")
        print("\n--dry-run: nothing sent.")
        return 0

    counts = run_all(records, args.results_root, concurrency=args.concurrency,
                     timeout=args.request_timeout)
    print(f"done: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

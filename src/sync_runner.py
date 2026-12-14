# Sends the grid to Nebius /v1/chat/completions and writes one leaf per request.
# Leaves that already succeeded are skipped, so a run can be restarted.
# Needs NEBIUS_API_KEY.

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from paths import leaf_dir
from results_io import write_result_json

URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
RETRY_STATUS = {408, 429, 500, 502, 503, 504}

# latest rate-limit headers, shown in the progress line
_LIMITS: dict[str, str] = {}
_LIMITS_LOCK = threading.Lock()


def _record_limits(headers) -> None:
    keep = ("x-ratelimit-remaining-requests", "x-ratelimit-limit-requests",
            "x-ratelimit-remaining-tokens", "x-ratelimit-limit-tokens",
            "x-ratelimit-over-limit")
    snap = {k: headers.get(k) for k in keep if headers.get(k) is not None}
    if snap:
        with _LIMITS_LOCK:
            _LIMITS.update(snap)


def limits_summary() -> str:
    with _LIMITS_LOCK:
        s = dict(_LIMITS)
    if not s:
        return ""
    req = f"{s.get('x-ratelimit-remaining-requests','?')}/{s.get('x-ratelimit-limit-requests','?')}"
    tok = f"{s.get('x-ratelimit-remaining-tokens','?')}/{s.get('x-ratelimit-limit-tokens','?')}"
    over = "  OVER-LIMIT" if s.get("x-ratelimit-over-limit") == "yes" else ""
    return f"  req {req}  tok {tok}{over}"


def extract_test_code(content: str, allow_unclosed: bool = False) -> tuple[str | None, bool]:
    """Returns (code from the first ```python block, had <think> block).
    allow_unclosed also accepts a fence that is never closed; only use it when
    finish_reason is "stop", not for truncated answers."""
    had_think = "<think>" in content
    if had_think:
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.S)
        content = re.sub(r"^.*?</think>", "", content, flags=re.S) if "</think>" in content else content
    # some answers print the opening fence twice; the gap between the two is not the code
    content = re.sub(r"```python\s*\n(?=```python\s*\n)", "", content)
    m = re.search(r"```(?:python)?\s*\n(.*?)```", content, flags=re.S)
    if m:
        return m.group(1).strip(), had_think
    if allow_unclosed:
        m = re.search(r"```(?:python)?\s*\n(.*)", content, flags=re.S)
        if m:
            return m.group(1).strip(), had_think
    return None, had_think


def build_request_body(model_id: str, messages: list, params: dict) -> dict:
    return {"model": model_id, "messages": messages, **params}


def request_as_curl(model_id: str, messages: list, params: dict) -> str:
    """The request as a curl command, with the key left as $NEBIUS_API_KEY."""
    body = json.dumps(build_request_body(model_id, messages, params), indent=2, ensure_ascii=False)
    return (
        f"# Exact request sent to the provider. API key redacted - to reproduce:\n"
        f"#   export NEBIUS_API_KEY=<your key>\n"
        f"curl {URL} \\\n"
        f"  -H \"Authorization: Bearer $NEBIUS_API_KEY\" \\\n"
        f"  -H \"Content-Type: application/json\" \\\n"
        f"  --data-binary @- <<'JSON'\n"
        f"{body}\n"
        f"JSON\n"
    )


def call_model(messages: list, model_id: str, params: dict, timeout: float,
               max_retries: int = 5) -> tuple[dict, str]:
    """Returns (parsed response or {"error": ...}, raw response body)."""
    body = build_request_body(model_id, messages, params)
    data = json.dumps(body).encode()
    for attempt in range(max_retries):
        req = urllib.request.Request(
            URL, data=data,
            headers={"Authorization": f"Bearer {os.environ['NEBIUS_API_KEY']}",
                     "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                _record_limits(r.headers)
                raw = r.read().decode("utf-8", "replace")
                return json.loads(raw), raw
        except urllib.error.HTTPError as e:
            _record_limits(e.headers)
            detail = e.read().decode("utf-8", "replace")
            if e.code not in RETRY_STATUS or attempt == max_retries - 1:
                return {"error": f"HTTP {e.code}: {detail[:300]}"}, detail
        except Exception as e:  # network errors and timeouts: retry
            if attempt == max_retries - 1:
                return {"error": f"{type(e).__name__}: {e}"}, ""
        time.sleep(min(2 ** attempt, 30) + random.uniform(0, 1))
    return {"error": "retries exhausted"}, ""


def _write_prompt_txt(leaf: Path, messages: list) -> None:
    blocks = [f"===== message[{i}] role={m.get('role', '?')} =====\n{m.get('content', '')}"
              for i, m in enumerate(messages)]
    (leaf / "prompt.txt").write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def run_record(record, results_root: Path, timeout: float) -> str:
    leaf = leaf_dir(results_root, record.leaf)
    meta_path = leaf / "metadata.json"
    # failed leaves also have a metadata.json and are retried
    if meta_path.exists() and "error" not in json.loads(meta_path.read_text()):
        return "skip"

    started = time.time()
    resp, raw_response = call_model(record.messages, record.model.model_id, record.params, timeout)

    leaf.mkdir(parents=True, exist_ok=True)
    (leaf / "request.txt").write_text(
        request_as_curl(record.model.model_id, record.messages, record.params), encoding="utf-8")
    _write_prompt_txt(leaf, record.messages)
    (leaf / "response_raw.txt").write_text(raw_response, encoding="utf-8")

    if "error" in resp:
        write_result_json(leaf / "metadata.json", {
            "leaf": asdict(record.leaf), "model_id": record.model.model_id,
            "llm_display_name": record.model.display, "template_name": record.template.name,
            "params": record.params, "error": resp["error"],
            "request_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        return "error"

    choice = resp["choices"][0]
    content = choice["message"].get("content") or ""
    code, had_think = extract_test_code(content, allow_unclosed=choice["finish_reason"] == "stop")

    write_result_json(leaf / "metadata.json", {
        "leaf": asdict(record.leaf),
        "model_id": record.model.model_id,
        "llm_display_name": record.model.display,
        "template_name": record.template.name,
        "temperature": record.params.get("temperature"),
        "seed": record.params.get("seed"),
        "params": record.params,
        "messages": record.messages,
        "response_text": content,
        "reasoning_content": choice["message"].get("reasoning_content"),
        "finish_reason": choice["finish_reason"],
        "usage": resp["usage"],
        "had_think_block": had_think,
        "code_extracted": code is not None,
        "elapsed_s": round(time.time() - started, 1),
        "request_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    if code is not None:
        (leaf / "test_generated.py").write_text(code + "\n", encoding="utf-8")
        return "ok" if choice["finish_reason"] != "length" else "truncated"
    return "no_code"


def run_all(records, results_root: Path, concurrency: int = 16,
            timeout: float = 300) -> dict:
    counts: dict[str, int] = {}
    lock = threading.Lock()
    done = 0
    total = len(records)
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(run_record, r, results_root, timeout): r for r in records}
        for fut in as_completed(futures):
            status = fut.result()
            with lock:
                counts[status] = counts.get(status, 0) + 1
                done += 1
                if done % 25 == 0 or done == total:
                    rate = done / max(time.time() - t0, 1e-9)
                    eta = (total - done) / rate / 60 if rate else 0
                    print(f"  {done}/{total}  {counts}  {rate*60:.0f}/min  eta {eta:.0f}m"
                          f"{limits_summary()}", flush=True)
    return counts

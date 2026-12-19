"""Calls to Claude through the Claude Code CLI (`claude -p`), with a usage guard.

Calls go through the user's claude.ai login, so they count against the Pro
subscription's limits and not a separate API bill. This holds only while
`ANTHROPIC_API_KEY` is unset (Claude Code would bill the API otherwise), so
`call` refuses to run when it is set. `total_cost_usd` in the CLI's output is a
list-price estimate, not a charge.

`run_jobs` sends many prompts with a few parallel workers, appends every
response to a JSONL file and skips ids already in it, so a stopped run resumes
where it left off. Every `check_every` calls it reads `/usage` (free, no model
call) and stops when the session or weekly meter has risen more than allowed.
"""

import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Set by a parent Claude Code session; a nested `claude -p` must not inherit them
_PARENT_VARS = ("CLAUDE_CODE_CHILD_SESSION", "CLAUDE_CODE_SESSION_ID")
_BASE = ["claude", "-p", "--output-format", "json", "--no-session-persistence"]


class UsageLimitReached(RuntimeError):
    """The usage meter rose more than the run allows."""


def _env() -> dict:
    if os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError(
            "ANTHROPIC_API_KEY is set: `claude -p` would bill the API instead of "
            "the subscription. Unset it first."
        )
    return {k: v for k, v in os.environ.items() if k not in _PARENT_VARS}


def call(
    prompt: str,
    system: str,
    schema: dict | None = None,
    model: str = "haiku",
    effort: str = "low",
    timeout: int = 300,
) -> dict:
    """One headless call without tools, settings or MCP; returns the CLI's JSON."""
    args = _BASE + [
        "--model", model, "--effort", effort, "--tools", "",
        "--system-prompt", system, "--setting-sources", "", "--strict-mcp-config",
    ]  # fmt: skip
    if schema is not None:
        args += ["--json-schema", json.dumps(schema)]
    out = subprocess.run(
        args + [prompt],
        check=False,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if not out.stdout.strip():
        raise RuntimeError(f"claude -p returned nothing: {out.stderr.strip()[:500]}")
    return json.loads(out.stdout)


def usage() -> tuple[int, int]:
    """(session %, weekly %) from `/usage`; free, no model call."""
    out = subprocess.run(
        _BASE + ["/usage"],
        check=False,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    text = json.loads(out.stdout)["result"]
    session = re.search(r"Current session: (\d+)% used", text)
    week = re.search(r"Current week \(all models\): (\d+)% used", text)
    if not (session and week):
        raise RuntimeError(f"cannot parse /usage output: {text[:300]}")
    return int(session.group(1)), int(week.group(1))


def _summary(job_id: str, raw: dict) -> dict:
    tok_in = tok_out = 0
    for m in raw.get("modelUsage", {}).values():
        tok_in += (
            m["inputTokens"] + m["cacheReadInputTokens"] + m["cacheCreationInputTokens"]
        )
        tok_out += m["outputTokens"]
    return {
        "id": job_id,
        "models": list(raw.get("modelUsage", {})),
        "is_error": raw.get("is_error", True),
        "output": raw.get("structured_output"),
        "result": raw.get("result"),
        "tokens_in": tok_in,
        "tokens_out": tok_out,
        "list_cost_usd": raw.get("total_cost_usd", 0.0),
    }


def load_results(path: Path) -> dict[str, dict]:
    """Successful responses in a JSONL file, by id (the last one wins)."""
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            if not rec["is_error"] and rec["output"] is not None:
                done[rec["id"]] = rec
    return done


def run_jobs(
    jobs: list[tuple],
    out_path: Path,
    system: str,
    schema: dict | None = None,
    model: str = "haiku",
    effort: str = "low",
    workers: int = 4,
    check_every: int = 25,
    max_week_pp: int = 5,
    max_session_pp: int = 20,
    validate=None,
) -> None:
    """Send jobs not yet answered in `out_path`, under the usage guard.

    A job is (id, prompt) or (id, prompt, schema); a job's own schema replaces
    `schema`. `validate(job, output)` returns an error message or None; an
    answer that fails it is retried once, then recorded as an error (retried on
    the next run, never scored). The schema alone does not guarantee complete
    answers: `required` is not enforced.

    The guard compares with the meter at the start of the run. When a meter
    falls (its window reset), its starting point moves down with it.
    """
    done = load_results(out_path)
    todo = [j for j in jobs if j[0] not in done]
    print(f"{len(jobs)} jobs, {len(done)} done, {len(todo)} to run", flush=True)
    if not todo:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    s0, w0 = usage()
    print(f"usage at start: session {s0}%, week {w0}%", flush=True)
    log_path = out_path.with_suffix(".usage.jsonl")
    sent = tokens_in = tokens_out = 0
    t0 = time.time()

    def one(job):
        job_id, prompt = job[:2]
        tokens = [0, 0]
        for _ in range(2):
            try:
                raw = call(
                    prompt, system, job[2] if len(job) > 2 else schema, model, effort
                )
            except Exception as e:  # noqa: BLE001 - recorded and retried on the next run
                raw = {"is_error": True, "result": f"{type(e).__name__}: {e}"}
            rec = _summary(job_id, raw)
            tokens[0] += rec["tokens_in"]
            tokens[1] += rec["tokens_out"]
            if not rec["is_error"] and rec["output"] is not None and validate:
                problem = validate(job, rec["output"])
                if problem:
                    rec["is_error"] = True
                    rec["result"] = f"invalid: {problem}; {rec['result']}"[:2000]
            if not rec["is_error"] and rec["output"] is not None:
                break
        rec["tokens_in"], rec["tokens_out"] = tokens
        return rec

    with ThreadPoolExecutor(workers) as pool, open(out_path, "a") as f:
        for start in range(0, len(todo), check_every):
            for rec in pool.map(one, todo[start : start + check_every]):
                f.write(json.dumps(rec) + "\n")
                sent += 1
                tokens_in += rec["tokens_in"]
                tokens_out += rec["tokens_out"]
                if rec["is_error"] or rec["output"] is None:
                    print(
                        f"  error {rec['id']}: {str(rec['result'])[:200]}", flush=True
                    )
            f.flush()
            s, w = usage()
            s0, w0 = min(s0, s), min(w0, w)
            with open(log_path, "a") as lf:
                lf.write(json.dumps({
                    "time": time.time(), "sent": sent, "tokens_in": tokens_in,
                    "tokens_out": tokens_out, "session_pct": s, "week_pct": w,
                }) + "\n")  # fmt: skip
            print(
                f"{sent}/{len(todo)} sent ({time.time() - t0:.0f} s), "
                f"{tokens_in:,} in / {tokens_out:,} out tokens; "
                f"session {s}% (+{s - s0}), week {w}% (+{w - w0})",
                flush=True,
            )
            if w - w0 > max_week_pp or s - s0 > max_session_pp:
                raise UsageLimitReached(
                    f"usage rose by session +{s - s0} pp, week +{w - w0} pp; "
                    "stopped (rerun to resume)"
                )

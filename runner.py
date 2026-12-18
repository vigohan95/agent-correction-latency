"""Run the next pairs of a pairs.py plan and keep a receipt for every attempt, including ones that leave no export.

    runner.py <plan-directory> [--pairs 1]

No retries: a failed or unfinished pair stops the batch so the machine can be checked first.
SENTRY_DSN and SENTRY_ORG come from the environment; the DSN is never printed.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

import pairs
import isolated
from native_usage import JOURNAL

ROOT = Path(__file__).resolve().parent
# order matters: the SDK wraps an HTTP or parsing failure from our response hook in APIConnectionError
MARKERS = (("WorkerError", "fixture_worker"), ("APITimeoutError", "model_timeout"),
           ("local inference failed with HTTP", "model_http"), ("unexpected local request", "model_http"),
           ("unexpected model or response identity", "model_response"), ("invalid native token counts", "model_response"),
           ("no input tokens", "model_response"), ("APIConnectionError", "model_unreachable"))


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def category(code, failure, stderr, export):
    if code == 0 and export.exists():
        return "completed"
    # the agent's own failure record names the whole exception chain; stderr is the fallback
    text = " ".join(failure.get("chain", [])) if failure else stderr
    for marker, name in MARKERS:
        if marker in text:
            return name
    return "agent_error" if code else "no_export"


def server_command_line():
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" | "
                          "ForEach-Object { $_.CommandLine }"], capture_output=True, text=True).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def preflight(plan):
    """Refuse to start unless the machine still matches what the plan pinned."""
    problems = []
    if sys.version.split()[0] != plan["python"]:
        problems.append(f"python {sys.version.split()[0]} != {plan['python']}")
    if pairs.pinned_root() != plan["root"]:
        problems.append("runtime timeouts or hashes differ from the plan")
    if pairs.code_digest() != plan["code_sha256"]:
        problems.append("harness code differs from the version the plan pinned")
    env = plan["manifest"]
    if pairs.digest(pairs.manifest(plan["model"], env["server_dir"], env["server_args"][1])) != plan["manifest_sha256"]:
        problems.append("dependencies, WASI files, server binaries or model file differ from the manifest")
    running = server_command_line()
    if len(running) != 1 or not running[0].endswith(" ".join(env["server_args"])):
        problems.append("llama-server is not the single process started with the manifest arguments: "
                        + " ".join(env["server_args"]))
    try:
        with urllib.request.urlopen(pairs.ENDPOINT + "/v1/models", timeout=10) as r:
            served = [m["id"] for m in json.load(r)["data"]]
        if served != [plan["model"]]:
            problems.append(f"server offers {served}")
    except OSError as exc:
        problems.append(f"model server not ready: {exc}")
    return problems


def environment():
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
    for key in ("SENTRY_DSN", "SENTRY_ORG"):
        if not env.get(key):
            raise SystemExit(f"set {key} before a formal run")
    env.update(pairs.ENV)
    return env


def attempt(folder, run, env, log, stamp=None):
    export = Path(run["argv"][run["argv"].index("--out") + 1])
    logs = folder / "logs"
    logs.mkdir(exist_ok=True)
    out, err = logs / (run["file"] + ".stdout.txt"), logs / (run["file"] + ".stderr.txt")
    base = {"file": run["file"], "pair": run["pair"], "variant": run["variant"]}
    log({**base, **(stamp or {}), "event": "started", "at": now(), "commit_headroom_mb": isolated.commit_headroom_mb()})
    try:
        with out.open("w", encoding="utf-8") as fo, err.open("w", encoding="utf-8") as fe:
            code = subprocess.run(run["argv"], cwd=ROOT, env=env, stdout=fo, stderr=fe).returncode
    except OSError as exc:
        log({**base, "event": "finished", "at": now(), "exit_code": None, "category": "runner_error",
             "error": repr(exc), "export": export.exists(), "commit_headroom_mb": isolated.commit_headroom_mb()})
        return False
    stderr = err.read_text(encoding="utf-8", errors="replace")
    record = export.with_name(export.name + ".failure.json")
    failure = json.loads(record.read_text(encoding="utf-8")) if record.exists() else None
    journal = export.with_name(export.name + JOURNAL)
    result = {**base, "event": "finished", "at": now(), "exit_code": code,
              "category": category(code, failure, stderr, export), "export": export.exists(),
              "journal_lines": len(journal.read_bytes().splitlines()) if journal.exists() else None,
              "stdout": out.name, "stderr": err.name, "commit_headroom_mb": isolated.commit_headroom_mb()}
    log(result)
    return result["category"] == "completed"


def pending(runs, receipts):
    """Pairs still to run, in plan order. Any partly run pair stops everything until someone looks at it."""
    todo = []
    for i in range(0, len(runs), 2):
        files = [r["file"] for r in runs[i:i + 2]]
        mine = [r for r in receipts if r["file"] in files]
        if not mine:
            todo.append(runs[i:i + 2])
            continue
        done = [r for r in mine if r["event"] == "finished" and r.get("category") == "completed"]
        if todo or len(mine) != 4 or len(done) != 2:
            raise SystemExit(f"{runs[i]['pair']} is incomplete or out of order; see {pairs.RECEIPTS}")
    return todo


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--pairs", type=int, default=1)
    a = ap.parse_args()
    folder = a.folder.resolve()
    raw = (folder / "plan.json").read_bytes()
    plan = json.loads(raw)
    receipts, corrupt = pairs.read_receipts(folder)
    if corrupt:
        sys.exit(f"corrupt receipt lines {corrupt}")
    todo = pending(plan["runs"], receipts)
    problems = preflight(plan)
    if problems:
        sys.exit("not started: " + "; ".join(problems))
    stamp = {"plan_sha256": hashlib.sha256(raw).hexdigest(), "root_sha256": pairs.digest(pairs.pinned_root())}
    env = environment()
    path = folder / pairs.RECEIPTS

    def log(record):
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps({k: v for k, v in record.items() if k not in ("stdout", "stderr")}), flush=True)

    for pair in todo[:a.pairs]:
        for run in pair:
            if not attempt(folder, run, env, log, stamp):
                sys.exit(f"stopped after {run['file']}; see {pairs.RECEIPTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

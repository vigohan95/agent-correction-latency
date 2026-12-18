"""Prepare an offline study, then audit raw exports. Never execute the recorded agent argv; runner.py does.

    pairs.py plan <new-directory> --model <exact-model-id> --server-dir <llama.cpp dir> --model-file <gguf> [--seed N]
    pairs.py audit <directory>

Keep the original plan with the exports. A clean audit still needs a Sentry readback
and screenshot review. Keep retries and every .responses.jsonl beside the exports in traces/.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch

from shim import FIXTURES
from native_usage import JOURNAL, verify_journal
import isolated

VARIANTS = {"v1": "v1-drain-between-turns", "v2": "v2-check-before-tool"}
ENDPOINT = "http://127.0.0.1:8080"
# runner.py injects these; one request took 825 s and one test run 40 s in the 12-16 preflight
ENV = {"MODEL_TIMEOUT_S": "1800", "FIXTURE_TIMEOUT_S": "240", "FIXTURE_WASMTIME": "host"}
RECEIPTS = "attempts.jsonl"
ROOT = Path(__file__).resolve().parent
CODE = ("*.py", "tests/*.py")


ROOT_KEYS = {"inference.timeout_s", "fixture.timeout_s", "fixture.wasmtime_source", "fixture.wasmtime_version",
             "fixture.wasmtime_dll_sha256", "fixture.python_wasm_sha256"}
PACKAGES = ("sentry_sdk", "anthropic", "httpx2", "pytest")


def tree_digest(base, patterns):
    h = hashlib.sha256()
    names = {p.relative_to(base).as_posix() for pattern in patterns for p in base.glob(pattern) if p.is_file()}
    for name in sorted(n for n in names if "__pycache__" not in n):
        h.update(name.encode() + b"\0" + (base / name).read_bytes() + b"\0")
    return h.hexdigest()


def code_digest():
    # pin the harness files rather than HEAD, so a docs commit does not void a plan
    return tree_digest(ROOT, CODE)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def server_args(model, model_file):
    return ["-m", Path(model_file).as_posix(), "--alias", model, "--host", "127.0.0.1", "--port", ENDPOINT.rsplit(":", 1)[1],
            "-c", "16384", "-np", "1", "-t", "8", "--jinja"]


def manifest(model, server_dir, model_file):
    """Everything outside the harness that can change a result; runner.py recomputes it before each start."""
    import importlib.metadata
    server_dir = Path(server_dir)
    return {"python": sys.version.split()[0],
            "packages": {name: importlib.metadata.version(name.replace("_", "-")) for name in PACKAGES},
            "wasmtime": tree_digest(isolated.HOST_RUNTIME, ["**/*"]),
            "wasi_lib": tree_digest(isolated.BASE / "python", ["lib/**/*", "python.wasm"]),
            "wasi_libs": tree_digest(isolated.BASE / "libs", ["**/*"]),
            "server_binaries": tree_digest(server_dir, ["*.exe", "*.dll"]),
            "server_dir": server_dir.as_posix(),
            "server_args": server_args(model, model_file),
            "model_sha256": isolated.sha256(model_file)}


def check_root(root):
    # a plan must not be able to relax its own pins
    if (set(root) != ROOT_KEYS or root["inference.timeout_s"] != float(ENV["MODEL_TIMEOUT_S"])
            or root["fixture.timeout_s"] != float(ENV["FIXTURE_TIMEOUT_S"])
            or root["fixture.wasmtime_source"] != ENV["FIXTURE_WASMTIME"]):
        raise ValueError("plan root is incomplete or differs from the fixed run settings")


def pinned_root():
    """Root attributes every formal trace must carry, read from the runtime the batch is locked to."""
    with patch.dict(os.environ, ENV):
        return {"inference.timeout_s": float(ENV["MODEL_TIMEOUT_S"]), **isolated.provenance()}


def design(folder, model, seed, root):
    rng = random.Random(seed)
    fixtures = sorted(FIXTURES)
    rng.shuffle(fixtures)
    # Each fixture runs once per trigger, in opposite orders; each trigger gets three pairs per order.
    groups = []
    for i, fixture in enumerate(fixtures):
        groups += [(fixture, "chat", 50, i % 2), (fixture, "run_tests", 0, 1 - i % 2)]
    rng.shuffle(groups)
    runs = []
    for n, (fixture, trigger, delay, reverse) in enumerate(groups, 1):
        pair = f"pair-{seed}-{n:02d}"
        for variant in (("v2", "v1") if reverse else ("v1", "v2")):
            filename = f"{pair}-{variant}.json"
            argv = [sys.executable, "-X", "utf8", "agent.py",
                    "--backend", "local", "--endpoint", ENDPOINT, "--model", model, "--pair-id", pair, "--variant", variant,
                    "--fixture", fixture, "--trigger", trigger, "--trigger-delay", str(delay / 1000),
                    "--slow", "0", "--out", str(folder / "traces" / filename)]
            runs.append(dict(pair=pair, variant=variant, fixture=fixture, file=filename,
                             trigger=trigger, delay_ms=delay, slow_ms=0, argv=argv))
    return dict(seed=seed, model=model, env=ENV, root=root, runs=runs)


def prepare(folder, model, seed, root=None, commit=None, env=None):
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "traces").mkdir()
    plan = design(folder, model, seed, root or pinned_root())
    check_root(plan["root"])
    plan.update(python=sys.version.split()[0], commit=commit, code_sha256=code_digest(),
                manifest=env, manifest_sha256=digest(env))
    (folder / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")


def read_receipts(folder):
    good, bad = [], []
    path = folder / RECEIPTS
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    for n, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
            if record["event"] not in ("started", "finished") or not isinstance(record["file"], str):
                raise ValueError
        except (ValueError, TypeError, KeyError):
            bad.append(n)
            continue
        good.append(record)
    return good, bad


def receipt_errors(mine, row, plan_sha, root_sha, journal_lines):
    """A trace only enters the results with exactly one clean started -> finished pair of receipts."""
    events = [r["event"] for r in mine]
    if not events:
        return ["no receipt"]
    if events.count("started") > 1:
        return ["repeated attempt"]
    if events != ["started", "finished"]:
        return ["unfinished attempt" if events == ["started"] else "receipt order"]
    start, end = mine
    errors = []
    if start.get("plan_sha256") != plan_sha:
        errors.append("receipt from another plan")
    if start.get("root_sha256") != root_sha:
        errors.append("runtime differed at start")
    if any(r.get("pair") != row.get("pair") or r.get("variant") != row.get("variant") for r in mine):
        errors.append("receipt identity")
    if (end.get("category"), end.get("exit_code"), end.get("export")) != ("completed", 0, True):
        errors.append("attempt not completed")
    if end.get("journal_lines") != journal_lines:
        errors.append("receipt journal count")
    return errors


def inspect(path, row, model, pinned):
    errors = row["errors"]
    raw = path.read_bytes()
    row["sha256"] = hashlib.sha256(raw).hexdigest()
    d = json.loads(raw)
    try:
        row["journal_sha256"] = verify_journal(path, d.get("native_responses"))
    except (OSError, ValueError) as exc:
        errors.append(f"invalid journal: {exc}")
    segment, = [s for s in d["spans"] if s["is_segment"]]
    root = segment["attributes"]
    row["start"] = float(segment["start_timestamp"])
    row["end"] = float(segment["end_timestamp"])
    if not 0 < row["start"] <= row["end"] < math.inf:
        raise ValueError("invalid trace clock")
    row["trace_id"] = d["trace_id"]
    row["attempt"] = [root["experiment.pair_id"], root["agent.variant"]]
    if d.get("proof_version") != 4:
        errors.append("proof version")
    errors.extend(k for k, v in pinned.items() if root.get(k) != v)
    if d["backend"] != "local" or d.get("endpoint") != ENDPOINT or d["model"] != model:
        errors.append("backend/model")
    if "pair" in row:
        expected = {"agent.variant": VARIANTS[row["variant"]], "fixture.id": row["fixture"],
                    "experiment.pair_id": row["pair"], "experiment.trigger": row["trigger"],
                    "experiment.trigger_delay_ms": row["delay_ms"], "experiment.slow_ms": row["slow_ms"],
                    "gen_ai.request.model": model}
        errors.extend(k for k, v in expected.items() if root.get(k) != v)
    chats = [s["attributes"] for s in d["spans"] if s["attributes"].get("sentry.op") == "gen_ai.chat"]
    if any(a["gen_ai.request.model"] != model for a in chats):
        errors.append("chat request model")
    row["responses"] = sorted({a["gen_ai.response.model"] for a in chats})
    if len(row["responses"]) != 1 or not row["responses"][0]:
        errors.append("unstable or absent response model")
    check = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "check_trace.py"),
                            str(path), "--publishable"], capture_output=True, encoding="utf-8")
    if check.returncode:
        lines = (check.stderr or check.stdout).splitlines()
        errors.append("check_trace: " + (lines[-1] if lines else "failed"))
    return root


def audit(folder):
    folder = folder.resolve()
    raw_plan = (folder / "plan.json").read_bytes()
    plan = json.loads(raw_plan)
    check_root(plan["root"])
    expected = design(folder, plan["model"], plan["seed"], plan["root"])
    if {k: plan.get(k) for k in expected} != expected or plan.get("manifest_sha256") != digest(plan.get("manifest")):
        raise ValueError("plan differs from the seeded design")
    plan_sha, root_sha = hashlib.sha256(raw_plan).hexdigest(), digest(plan["root"])
    receipts, corrupt = read_receipts(folder)
    rows = plan["runs"]
    planned = len(rows)
    traces = folder / "traces"
    exports = {p.name for p in traces.glob("*.json")}
    journals = {p.name.removesuffix(JOURNAL) for p in traces.glob("*" + JOURNAL)}
    extra = (exports | journals) - {r["file"] for r in rows}
    rows.extend({"file": f} for f in sorted(extra))
    roots = {}
    for row in rows:
        row.pop("argv", None)
        row["errors"] = [] if "pair" in row else ["unexpected file"]
        # infrastructure failures count as attempts but stay apart from model behaviour
        mine = [r for r in receipts if r["file"] == row["file"]]
        row["attempts"] = sum(r["event"] == "started" for r in mine)
        done = [r for r in mine if r["event"] == "finished"]
        if row["attempts"] > len(done):
            row["failure"] = "unfinished (still running or runner died)"
        elif done and done[-1].get("category") != "completed":
            row["failure"] = done[-1].get("category")
        if row["file"] not in exports:
            row["errors"].append("missing")
            if row["file"] in journals:
                row["errors"].append("orphan journal")
            continue
        journal = traces / (row["file"] + JOURNAL)
        lines = len(journal.read_bytes().splitlines()) if journal.exists() else None
        row["errors"].extend(receipt_errors(mine, row, plan_sha, root_sha, lines))
        try:
            roots[row["file"]] = inspect(traces / row["file"], row, plan["model"], plan["root"])
        except FileNotFoundError:
            row["errors"].append("missing")
        except (KeyError, TypeError, AttributeError, ValueError, OSError) as exc:
            row["errors"].append(f"invalid export: {exc}")
    for key, reason in (("trace_id", "duplicate trace"), ("attempt", "duplicate attempt")):
        counts = Counter(json.dumps(r[key]) for r in rows if key in r)
        for row in rows:
            if key in row and counts[json.dumps(row[key])] > 1:
                row["errors"].append(reason)
    for first, second in zip(rows[:planned:2], rows[1:planned:2]):
        if first["errors"] or second["errors"]:
            continue
        for row in (first, second):
            if first["responses"] != second["responses"]:
                row["errors"].append("response model changed")
            if first["end"] > second["start"]:
                row["errors"].append("pair order or overlap")
    for row in rows:
        if row["errors"]:
            continue
        a = roots[row["file"]]
        delivered = "interjection.delivered_ms" in a
        row.update(outcome=a["interjection.outcome"], phase=a.get("interjection.arrival_phase"),
                   sent="interjection.sent_ms" in a, pre_state=a.get("fixture.pre_state"),
                   observed_wait_ms=a.get("interjection.wait_ms"), chat_ms=a.get("interjection.chat_ms"),
                   tool_ms=a.get("interjection.tool_ms"), cancelled=a.get("interjection.cancelled_count"),
                   delivered_ms=a["interjection.wait_ms"] if delivered else None,
                   redirect_ms=a.get("interjection.redirect_ms"),
                   corrected=delivered and a["fixture.final_state"] == "b_only" and a["task.success"],
                   tokens=a["agent.input_tokens"] + a["agent.output_tokens"])
    rows.extend({"file": f"{RECEIPTS}:{n}", "errors": ["corrupt receipt"]} for n in corrupt)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    create = modes.add_parser("plan")
    create.add_argument("folder", type=Path)
    create.add_argument("--model", required=True)
    create.add_argument("--seed", type=int, default=20261214)
    create.add_argument("--server-dir", required=True)
    create.add_argument("--model-file", required=True)
    modes.add_parser("audit").add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.action == "plan":
        git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        if any(line.endswith(".py") for line in git("status", "--porcelain", "--", *CODE).splitlines()):
            sys.exit("commit the harness before planning")
        head = git("rev-parse", "HEAD").strip()
        env = manifest(args.model, args.server_dir, args.model_file)
        prepare(args.folder, args.model, args.seed, commit=head, env=env)
        print("llama-server " + " ".join(env["server_args"]))
        return 0
    rows = audit(args.folder)
    print(json.dumps(rows, indent=2))
    return int(any(r["errors"] for r in rows))


if __name__ == "__main__":
    sys.exit(main())

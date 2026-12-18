import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

import pairs

ROOT = {"inference.timeout_s": 1800.0, "fixture.timeout_s": 240.0, "fixture.wasmtime_source": "host",
        "fixture.wasmtime_version": "51.0.0", "fixture.wasmtime_dll_sha256": "d" * 64,
        "fixture.python_wasm_sha256": "e" * 64}


@pytest.mark.parametrize("seed", [47, 48, 20261214])
def test_design_is_reproducible_and_counterbalanced(tmp_path, seed):
    plan = pairs.design(tmp_path, "example-model", seed, ROOT)
    assert plan == pairs.design(tmp_path, "example-model", seed, ROOT)
    assert plan != pairs.design(tmp_path, "example-model", seed + 1, ROOT)
    assert plan["env"] == {"MODEL_TIMEOUT_S": "1800", "FIXTURE_TIMEOUT_S": "240", "FIXTURE_WASMTIME": "host"}
    runs = plan["runs"]
    assert len(runs) == len({r["file"] for r in runs}) == 24
    assert len({r["pair"] for r in runs}) == 12
    first = runs[::2]
    assert Counter(r["variant"] for r in first) == {"v1": 6, "v2": 6}
    assert Counter((r["trigger"], r["delay_ms"]) for r in first) == {("chat", 50): 6, ("run_tests", 0): 6}
    assert {r["slow_ms"] for r in runs} == {0}
    assert Counter((r["trigger"], r["variant"]) for r in first) == {
        ("chat", "v1"): 3, ("chat", "v2"): 3, ("run_tests", "v1"): 3, ("run_tests", "v2"): 3}
    by_fixture = {}
    for r in first:
        by_fixture.setdefault(r["fixture"], {})[r["trigger"]] = r["variant"]
    assert len(by_fixture) == 6
    assert all(set(v) == {"chat", "run_tests"} and v["chat"] != v["run_tests"] for v in by_fixture.values())
    for a, b in zip(first, runs[1::2]):
        assert {a["variant"], b["variant"]} == {"v1", "v2"}
        for key in ("fixture", "pair", "trigger", "delay_ms", "slow_ms"):
            assert a[key] == b[key]
        for row in (a, b):
            cmd = row["argv"]
            flags = dict(zip(cmd[4::2], cmd[5::2]))
            assert cmd[1:4] == ["-X", "utf8", "agent.py"]
            assert flags["--variant"] == row["variant"]
            assert flags["--pair-id"] == row["pair"]
            assert flags["--model"] == "example-model"
            assert flags["--backend"] == "local"
            assert flags["--endpoint"] == "http://127.0.0.1:8080"
            assert flags["--slow"] == "0"
            assert Path(flags["--out"]) == tmp_path / "traces" / row["file"]


@pytest.fixture
def study(tmp_path, monkeypatch):
    def offline(cmd, **kw):
        assert Path(cmd[3]).name == "check_trace.py" and cmd[5:] == ["--publishable"]
        return SimpleNamespace(returncode=0, stdout="publishable=yes\nOK\n", stderr="")

    monkeypatch.setattr(pairs.subprocess, "run", offline)
    folder = tmp_path / "experiment"
    pairs.prepare(folder, "example-model", 47, ROOT, "0" * 40)
    with pytest.raises(FileExistsError):
        pairs.prepare(folder, "example-model", 47, ROOT, "0" * 40)
    runs = json.loads((folder / "plan.json").read_text(encoding="utf-8"))["runs"]
    return folder, runs


def sample(row, tid):
    root = {"agent.variant": pairs.VARIANTS[row["variant"]], "fixture.id": row["fixture"],
            "experiment.pair_id": row["pair"], "experiment.trigger": row["trigger"],
            "experiment.slow_ms": row["slow_ms"], "experiment.trigger_delay_ms": row["delay_ms"],
            "gen_ai.request.model": "example-model", "interjection.outcome": "not_triggered",
            "fixture.final_state": "a_only", "task.success": True, "fixture.basic": True,
            "agent.input_tokens": 7, "agent.output_tokens": 2, **ROOT}
    chat = {"sentry.op": "gen_ai.chat", "gen_ai.request.model": "example-model",
            "gen_ai.response.model": "example-snapshot"}
    return {"trace_id": tid, "model": "example-model", "backend": "local", "proof_version": 4,
            "native_responses": [json.dumps({"id": tid, "text": "中文\u2028回复"}, ensure_ascii=False, indent=2)],
            "endpoint": "http://127.0.0.1:8080",
            "spans": [{"attributes": root, "is_segment": True, "start_timestamp": 1, "end_timestamp": 2},
                      {"attributes": chat, "is_segment": False}]}


def export(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    journal = Path(str(path) + ".responses.jsonl")
    journal.write_text("".join(json.dumps(raw, ensure_ascii=False) + "\n" for raw in data["native_responses"]),
                       encoding="utf-8")
    write_receipts(path, data)
    return journal


def write_receipts(path, data, **finished):
    """What runner.py leaves for a clean attempt, replacing any earlier receipts for the same file."""
    folder = path.parent.parent
    root = data["spans"][0]["attributes"]
    who = {"file": path.name, "pair": root["experiment.pair_id"],
           "variant": {v: k for k, v in pairs.VARIANTS.items()}[root["agent.variant"]]}
    start = {**who, "event": "started", "plan_sha256": sha256((folder / "plan.json").read_bytes()).hexdigest(),
             "root_sha256": pairs.digest(ROOT)}
    end = {**who, "event": "finished", "category": "completed", "exit_code": 0, "export": True,
           "journal_lines": len(data["native_responses"]), **finished}
    receipts = folder / "attempts.jsonl"
    old = receipts.read_text(encoding="utf-8").splitlines() if receipts.exists() else []
    keep = [line for line in old if json.loads(line)["file"] != path.name]
    receipts.write_text("".join(line + "\n" for line in keep + [json.dumps(start), json.dumps(end)]), encoding="utf-8")


def test_missing_and_duplicates_stay_in_table(study):
    folder, runs = study
    rows = pairs.audit(folder)
    assert len(rows) == 24 and all(r["errors"] == ["missing"] and r["attempts"] == 0 for r in rows)
    for i in range(3):
        path = folder / "traces" / runs[i]["file"]
        export(path, sample(runs[i], "a" * 32 if i < 2 else "b" * 32))
    rows = pairs.audit(folder)
    assert all("duplicate trace" in r["errors"] for r in rows[:2])
    assert rows[2]["errors"] == []
    assert rows[2]["outcome"] == "not_triggered"
    assert rows[2]["delivered_ms"] is None and not rows[2]["corrected"]
    export(folder / "traces" / "retry.json", sample(runs[2], "c" * 32))
    rows = pairs.audit(folder)
    assert len(rows) == 25 and "unexpected file" in rows[-1]["errors"]
    assert "duplicate attempt" in rows[2]["errors"]


def test_mismatches_and_broken_exports_do_not_hide_other_runs(study, monkeypatch):
    folder, runs = study
    traces = folder / "traces"
    bad = sample(runs[0], "a" * 32)
    bad["spans"][0]["attributes"]["experiment.slow_ms"] = 3000
    export(traces / runs[0]["file"], bad)
    (traces / runs[1]["file"]).write_text("{")
    export(traces / runs[2]["file"], sample(runs[2], "b" * 32))
    monkeypatch.setattr(pairs.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=1, stdout="FAIL: not verified", stderr=""))
    rows = pairs.audit(folder)
    assert len(rows) == 24
    assert "experiment.slow_ms" in rows[0]["errors"]
    assert rows[1]["errors"] and "not verified" in str(rows[2]["errors"])
    assert all("outcome" not in r for r in rows)


def test_plan_cannot_be_silently_reordered(study):
    folder, runs = study
    manifest = folder / "plan.json"
    plan = json.loads(manifest.read_text(encoding="utf-8"))
    plan["runs"].reverse()
    manifest.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="plan"):
        pairs.audit(folder)


@pytest.mark.parametrize("field,value", [("backend", "api"), ("endpoint", "http://127.0.0.1:8999")])
def test_reject_unplanned_backend(study, field, value):
    folder, runs = study
    data = sample(runs[0], "c" * 32)
    data[field] = value
    export(folder / "traces" / runs[0]["file"], data)
    assert "backend/model" in pairs.audit(folder)[0]["errors"]


def test_wrong_run_order_and_model_drift(study):
    folder, runs = study
    for i in range(2):
        data = sample(runs[i], f"{i+1:032x}")
        data["spans"][0].update(start_timestamp=10-i*5, end_timestamp=11-i*5)
        data["spans"][1]["attributes"]["gen_ai.response.model"] += str(i)
        export(folder / "traces" / runs[i]["file"], data)
    a, b, *_ = pairs.audit(folder)
    for row in (a, b):
        assert "response model changed" in row["errors"]
        assert "pair order or overlap" in row["errors"]


def test_undelivered_wait_is_only_a_lower_bound(study):
    folder, runs = study
    d = sample(runs[0], "f" * 32)
    d["spans"][0]["attributes"].update({
        "interjection.outcome": "sent_not_delivered", "interjection.arrival_phase": "other",
        "interjection.sent_ms": 10, "interjection.wait_ms": 123, "task.success": False,
    })
    export(folder / "traces" / runs[0]["file"], d)
    row = pairs.audit(folder)[0]
    assert row["observed_wait_ms"] == 123 and row["delivered_ms"] is None
    assert row["phase"] == "other" and not row["corrected"]
    for version in (2, 3):
        d["proof_version"] = version
        export(folder / "traces" / runs[0]["file"], d)
        assert "proof version" in pairs.audit(folder)[0]["errors"]


@pytest.mark.parametrize("key,value", [("fixture.timeout_s", 30.0), ("inference.timeout_s", 900.0),
                                       ("fixture.wasmtime_source", "shift"), ("fixture.wasmtime_dll_sha256", None)])
def test_trace_must_carry_the_pinned_runtime(study, key, value):
    folder, runs = study
    d = sample(runs[0], "a" * 32)
    if value is None:
        del d["spans"][0]["attributes"][key]
    else:
        d["spans"][0]["attributes"][key] = value
    export(folder / "traces" / runs[0]["file"], d)
    row = pairs.audit(folder)[0]
    assert key in row["errors"] and "outcome" not in row


def test_receipts_separate_infrastructure_failure_from_not_run(study):
    folder, runs = study
    receipts = [{"file": runs[0]["file"], "event": "started"},
                {"file": runs[0]["file"], "event": "finished", "category": "fixture_worker"},
                {"file": runs[1]["file"], "event": "started"}]
    (folder / "attempts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in receipts), encoding="utf-8")
    rows = pairs.audit(folder)
    assert (rows[0]["attempts"], rows[0]["failure"], rows[0]["errors"]) == (1, "fixture_worker", ["missing"])
    assert (rows[1]["attempts"], rows[1]["failure"]) == (1, "unfinished (still running or runner died)")
    assert rows[2]["attempts"] == 0 and "failure" not in rows[2] and rows[2]["errors"] == ["missing"]


def test_pinned_root_reads_the_locked_runtime():
    root = pairs.pinned_root()
    assert root["inference.timeout_s"] == 1800.0 and root["fixture.timeout_s"] == 240.0
    assert root["fixture.wasmtime_source"] == "host" and root["fixture.wasmtime_version"] != "unknown"


def test_real_verifier_rejects_incomplete_data(tmp_path):
    folder = tmp_path / "incomplete"
    pairs.prepare(folder, "example-model", 47, ROOT, "0" * 40)
    row = json.loads((folder / "plan.json").read_text(encoding="utf-8"))["runs"][0]
    export(folder / "traces" / row["file"], sample(row, "a" * 32))
    result = pairs.audit(folder)[0]
    assert any("check_trace" in err for err in result["errors"])
    assert "outcome" not in result


def test_journal_preserves_multiline_responses_and_hash(study):
    folder, runs = study
    data = sample(runs[0], "a" * 32)
    data["native_responses"].append('{"id":"second"}')
    data["spans"].append(data["spans"][1])
    journal = export(folder / "traces" / runs[0]["file"], data)
    row = pairs.audit(folder)[0]
    assert not row["errors"]
    assert row["journal_sha256"] == sha256(journal.read_bytes()).hexdigest()


@pytest.mark.parametrize("issue", ["missing", "empty", "broken", "object", "reordered", "extra", "trim", "truncated"])
def test_bad_journal_excludes_only_its_export(study, issue):
    folder, runs = study
    data = sample(runs[0], "a" * 32)
    data["native_responses"].append('{"id":"second"}')
    path = folder / "traces" / runs[0]["file"]
    export(folder / "traces" / runs[2]["file"], sample(runs[2], "b" * 32))
    if issue == "missing":
        path.write_text(json.dumps(data), encoding="utf-8")
    else:
        journal = export(path, data)
        first, second = [json.dumps(raw) + "\n" for raw in data["native_responses"]]
        journal.write_text({
            "empty": "", "broken": first + '"unfinished', "object": "{}\n" + second,
            "reordered": second + first, "extra": first + second + second,
            "trim": first + json.dumps(data["native_responses"][1] + " ") + "\n",
            "truncated": first,
        }[issue], encoding="utf-8")
    rows = pairs.audit(folder)
    assert any("journal" in e for e in rows[0]["errors"])
    assert "outcome" not in rows[0]
    assert not rows[2]["errors"] and rows[2]["journal_sha256"]


def test_orphan_journals_include_failed_retries(study):
    folder, runs = study
    for name in (runs[0]["file"], "retry.json"):
        (folder / "traces" / (name + ".responses.jsonl")).write_text("", encoding="utf-8")
    rows = pairs.audit(folder)
    assert len(rows) == 25 and rows[-1]["file"] == "retry.json"
    assert "unexpected file" in rows[-1]["errors"]
    for row in (rows[0], rows[-1]):
        assert "orphan journal" in row["errors"] and "missing" in row["errors"]


@pytest.mark.parametrize("damage", ["none", "started-only", "failed", "twice", "identity", "plan", "runtime", "count"])
def test_trace_needs_one_clean_pair_of_receipts(study, damage):
    folder, runs = study
    path = folder / "traces" / runs[0]["file"]
    data = sample(runs[0], "a" * 32)
    export(path, data)
    receipts = folder / "attempts.jsonl"
    start, end = [json.loads(line) for line in receipts.read_text(encoding="utf-8").splitlines()]
    records = {"none": [], "started-only": [start], "twice": [start, end, start, end],
               "failed": [start, {**end, "category": "fixture_worker", "exit_code": 1}],
               "identity": [start, {**end, "variant": "other"}], "plan": [{**start, "plan_sha256": "0"}, end],
               "runtime": [{**start, "root_sha256": "0"}, end], "count": [start, {**end, "journal_lines": 9}]}[damage]
    receipts.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    row = pairs.audit(folder)[0]
    assert row["errors"] and "outcome" not in row


def test_corrupt_receipt_line_is_reported_not_fatal(study):
    folder, runs = study
    export(folder / "traces" / runs[0]["file"], sample(runs[0], "a" * 32))
    with (folder / "attempts.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"file": "pair-47')
    rows = pairs.audit(folder)
    assert rows[0]["errors"] == [] and rows[-1] == {"file": "attempts.jsonl:3", "errors": ["corrupt receipt"]}


@pytest.mark.parametrize("change", ["empty root", "short timeout", "manifest"])
def test_plan_cannot_relax_its_own_pins(study, change):
    folder, _ = study
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    if change == "empty root":
        plan["root"] = {}
    elif change == "short timeout":
        plan["root"]["fixture.timeout_s"] = 30.0
    else:
        plan["manifest"] = {"model_sha256": "0"}
    (folder / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValueError):
        pairs.audit(folder)

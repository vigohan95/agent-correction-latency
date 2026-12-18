import io
import json
import sys

import pytest

import runner


@pytest.mark.parametrize("code,stderr,exists,expected", [
    (0, "", True, "completed"),
    (0, "", False, "no_export"),
    (1, "isolated.WorkerError: WASI worker failed (exit 0xc0000005", False, "fixture_worker"),
    (1, "anthropic.APITimeoutError: Request timed out.", False, "model_timeout"),
    (1, "anthropic.APIConnectionError: Connection error.", False, "model_unreachable"),
    (1, "ValueError: local inference failed with HTTP 503", False, "model_http"),
    (1, "KeyError: 'x'", False, "agent_error"),
])
def test_category(tmp_path, code, stderr, exists, expected):
    export = tmp_path / "x.json"
    if exists:
        export.write_text("{}")
    assert runner.category(code, None, stderr, export) == expected


def test_wrapped_http_failure_is_not_called_unreachable(tmp_path):
    chain = ["APIConnectionError: Connection error.", "ValueError: local inference failed with HTTP 503"]
    assert runner.category(1, {"chain": chain}, "anthropic.APIConnectionError", tmp_path / "x.json") == "model_http"


def test_runner_launch_failure_still_finishes_the_receipt(tmp_path):
    run = {"file": "p-v1.json", "pair": "p", "variant": "v1",
           "argv": [str(tmp_path / "no-such-python.exe"), "--out", str(tmp_path / "p-v1.json")]}
    records = []
    assert runner.attempt(tmp_path, run, None, records.append) is False
    assert [r["event"] for r in records] == ["started", "finished"] and records[1]["category"] == "runner_error"


def test_partly_run_pairs_stop_the_batch():
    runs = [{"file": f"{p}-{v}.json"} | {"pair": p} for p in ("a", "b", "c") for v in ("v1", "v2")]
    ok = lambda f: [{"file": f, "event": "started"}, {"file": f, "event": "finished", "category": "completed"}]
    assert runner.pending(runs, ok("a-v1.json") + ok("a-v2.json")) == [runs[2:4], runs[4:6]]
    for receipts in (ok("a-v1.json"), ok("a-v1.json")[:1],
                     ok("a-v1.json") + [{"file": "a-v2.json", "event": "started"},
                                        {"file": "a-v2.json", "event": "finished", "category": "model_timeout"}],
                     ok("c-v1.json") + ok("c-v2.json")):
        with pytest.raises(SystemExit):
            runner.pending(runs, receipts)


def test_failed_attempt_leaves_both_receipts(tmp_path):
    out = tmp_path / "traces" / "p-v1.json"
    out.parent.mkdir()
    journal = out.with_name(out.name + ".responses.jsonl")
    journal.write_text('"a"\n"b"\n', encoding="utf-8")
    run = {"file": out.name, "pair": "p", "variant": "v1",
           "argv": [sys.executable, "-c", "import sys; sys.stderr.write('isolated.WorkerError: boom'); sys.exit(3)",
                    "--out", str(out)]}
    records = []
    assert runner.attempt(tmp_path, run, None, records.append) is False
    started, finished = records
    assert started["event"] == "started" and finished["event"] == "finished"
    assert (finished["exit_code"], finished["category"], finished["export"], finished["journal_lines"]) == \
        (3, "fixture_worker", False, 2)
    assert "boom" in (tmp_path / "logs" / finished["stderr"]).read_text(encoding="utf-8")
    json.dumps(records)


def test_preflight_refuses_a_drifted_machine(tmp_path, monkeypatch):
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"gguf")
    plan = {"python": "0.0.0", "root": {"fixture.timeout_s": 30.0}, "code_sha256": "0" * 64, "model": "m",
            "manifest": {"server_dir": str(tmp_path), "server_args": ["-m", str(model_file)]}, "manifest_sha256": "0"}
    # whatever is listening on 8080 here must not decide the result
    monkeypatch.setattr(runner, "server_command_line", lambda: [])
    reply = json.dumps({"data": [{"id": "other"}]}).encode()
    monkeypatch.setattr(runner.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(reply))
    problems = " ".join(runner.preflight(plan))
    for word in ("python", "runtime", "harness code", "manifest", "llama-server", "server offers ['other']"):
        assert word in problems

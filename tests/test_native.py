import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))


@pytest.fixture(scope="module")
def server():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, dict(self.headers), req))
            if req["model"] in ("redirect", "unavailable"):
                self.send_response(307 if req["model"] == "redirect" else 503)
                self.send_header("Location", "/should-never-arrive")
                self.end_headers()
                return
            start = len(req["messages"]) == 1
            reply = dict(type="message", role="assistant", model=req["model"],
                         id="msg-fake-1" if start else "msg-fake-2",
                         content=[dict(type="tool_use", id="call-1", name="read_file",
                                       input={"path": "util.py"})] if start else [dict(type="text", text="ok")],
                         stop_reason="tool_use" if start else "end_turn",
                         usage=dict(input_tokens=101 if start else 155, output_tokens=7,
                                    cache_read_input_tokens=10, cache_creation_input_tokens=1))
            if req["model"] == "missing":
                del reply["usage"]["input_tokens"]
            if req["model"] == "unknown-tool" and start:
                reply["content"][0]["name"] = "not_provided"
            if req["model"] == "plain":
                del reply["usage"]["cache_read_input_tokens"]
                del reply["usage"]["cache_creation_input_tokens"]
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(reply, indent=2).encode())

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{srv.server_port}", received
    finally:
        srv.shutdown()
        thread.join()
        srv.server_close()


def run(endpoint, path, model):
    env = dict(os.environ, SENTRY_DSN="", ANTHROPIC_API_KEY="test-sentinel", ANTHROPIC_AUTH_TOKEN="test-sentinel",
               ANTHROPIC_BASE_URL="http://127.0.0.1:1", HTTP_PROXY="http://127.0.0.1:1", NO_PROXY="")
    env.pop("ANTHROPIC_CUSTOM_HEADERS", None)
    return subprocess.run([sys.executable, "-X", "utf8", str(HERE / "agent.py"), "--backend", "local",
                           "--endpoint", endpoint, "--model", model, "--out", str(path)],
                          # importing anthropic alone took 14-47 s on the shared host on 12-16
                          capture_output=True, env=env, encoding="utf-8", timeout=300)


def validate(path, *flags):
    return subprocess.run([sys.executable, "-X", "utf8", str(HERE / "check_trace.py"), str(path), *flags],
                          capture_output=True, encoding="utf-8")


@pytest.mark.parametrize("url", ["", "http://localhost:1234", "http://127.0.0.1:0", "http://127.0.0.1:65536",
                                 "http://127.0.0.1:8080@remote.invalid", "https://remote.invalid:80",
                                 "http://127.0.0.1:8000/v1", "http://127.0.0.1:8000?model=x"])
def test_reject_non_loopback_or_ambiguous_endpoints(url):
    from native_usage import endpoint
    with pytest.raises(ValueError):
        endpoint(url)


@pytest.mark.parametrize("model", ["redirect", "unavailable", "missing"])
def test_fails_closed_without_retries(server, tmp_path, model):
    url, received = server
    received.clear()
    path = tmp_path / "trace.json"
    result = run(url, path, model)
    assert result.returncode != 0 and not path.exists()
    assert [r[0] for r in received] == ["/v1/messages"]


@pytest.fixture(scope="module")
def local(server, tmp_path_factory):
    url, received = server
    received.clear()
    path = tmp_path_factory.mktemp("native") / "trace.json"
    result = run(url, path, "unit-test-model")
    assert result.returncode == 0, result.stderr
    assert [r[0] for r in received] == ["/v1/messages"] * 2
    assert "test-sentinel" not in str(received) + path.read_text("utf-8")
    return path


def test_local_round_trip_without_dsn(local):
    d = json.loads(local.read_text("utf-8"))
    assert d["usage_source"] == "provider" and len(d["native_responses"]) == 2
    assert '\n  "type": "message"' in d["native_responses"][0]
    root = next(s["attributes"] for s in d["spans"] if s["is_segment"])
    assert root["agent.input_tokens"] == 278 and root["agent.output_tokens"] == 14
    result = validate(local)
    assert result.returncode == 0 and "publishable=no" in result.stdout, result.stdout + result.stderr
    assert validate(local, "--publishable").returncode == 1
    journal = Path(str(local) + ".responses.jsonl")
    assert [json.loads(line) for line in journal.read_bytes().splitlines()] == d["native_responses"]
    assert "process.command_args" not in local.read_text("utf-8")
    for span in d["spans"]:
        assert str(HERE) not in span["name"] and sys.executable not in span["name"]


@pytest.mark.parametrize("model", ["plain", "unknown-tool"])
def test_uncached_usage_and_tool_failures_are_kept(server, tmp_path, model):
    path = tmp_path / "attempt.json"
    result = run(server[0], path, model)
    assert result.returncode == 0, result.stderr
    trace = json.loads(path.read_text("utf-8"))
    root = next(s["attributes"] for s in trace["spans"] if s["is_segment"])
    assert root["agent.input_tokens"] == (256 if model == "plain" else 278)
    tool = next(s for s in trace["spans"] if s["attributes"]["sentry.op"] == "gen_ai.execute_tool")
    assert tool["status"] == ("error" if model == "unknown-tool" else "ok")
    checked = validate(path)
    assert checked.returncode == 0 and "publishable=no" in checked.stdout, checked.stdout


def test_one_pair_preflight_must_read_the_separate_journal(local, tmp_path):
    path = tmp_path / "one.json"
    trace = json.loads(local.read_text("utf-8"))
    trace.update(dsn_configured=True, trace_url=f"https://example.sentry.io/explore/traces/trace/{trace['trace_id']}/")
    path.write_text(json.dumps(trace), encoding="utf-8")
    journal = Path(str(path) + ".responses.jsonl")
    missing = validate(path, "--publishable")
    assert missing.returncode == 1 and "journal" in missing.stdout
    journal.write_text('"truncated"\n', encoding="utf-8")
    mismatch = validate(path, "--publishable")
    assert mismatch.returncode == 1 and "journal" in mismatch.stdout
    journal.write_bytes(Path(str(local) + ".responses.jsonl").read_bytes())
    assert validate(path, "--publishable").returncode == 0


@pytest.mark.parametrize("field", ["count", "duplicate", "model", "id", "call_id", "arguments", "bool_count",
                                   "missing_usage", "chat", "root", "origin", "usage_source", "hash",
                                   "runtime", "no_runtime", "no_conversation", "fake_url"])
def test_mismatched_native_response_is_invalid(local, tmp_path, field):
    d = json.loads(local.read_text("utf-8"))
    records = d["native_responses"]
    first = json.loads(records[0])
    chat = next(s["attributes"] for s in d["spans"] if s["attributes"]["sentry.op"] == "gen_ai.chat")
    root = next(s["attributes"] for s in d["spans"] if s["is_segment"])
    if field == "count":
        records.pop()
    elif field == "duplicate":
        records[1] = records[0]
    elif field in ("model", "id"):
        first[field] = "changed"
    elif field == "call_id":
        first["content"][0]["id"] = "changed"
    elif field == "arguments":
        first["content"][0]["input"]["path"] = "changed"
    elif field == "bool_count":
        first["usage"]["cache_creation_input_tokens"] = True
    elif field == "missing_usage":
        first.pop("usage")
    elif field == "chat":
        chat["gen_ai.usage.input_tokens"] += 1
        chat["gen_ai.usage.total_tokens"] += 1
        root["agent.input_tokens"] += 1
    elif field == "root":
        root["agent.output_tokens"] += 1
    elif field == "origin":
        d["endpoint"] = "https://remote.invalid:1234"
    elif field == "usage_source":
        d["usage_source"] = "estimate"
    elif field == "hash":
        records[1] += "\n"
    elif field == "runtime":
        root["fixture.runtime"] = "in-process"
    elif field == "no_runtime":
        del root["fixture.runtime"]
    elif field == "no_conversation":
        for span in d["spans"]:
            span["attributes"].pop("gen_ai.conversation.id", None)
    elif field == "fake_url":
        d.update(dsn_configured=True, trace_url="https://example.sentry.io/invalid/" + d["trace_id"])
    if field in {"model", "id", "call_id", "arguments", "bool_count", "missing_usage"}:
        from hashlib import sha256
        records[0] = json.dumps(first)
        chat["inference.response_sha256"] = sha256(records[0].encode()).hexdigest()
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(d), encoding="utf-8")
    if field == "fake_url":
        Path(str(path) + ".responses.jsonl").write_bytes(Path(str(local) + ".responses.jsonl").read_bytes())
    result = validate(path, "--publishable") if field == "fake_url" else validate(path)
    assert result.returncode == 1 and "publishable=no" in result.stdout, result.stdout + result.stderr
    if field == "fake_url":
        assert "trace_url missing" in result.stdout and "inconsistent journal" not in result.stdout

import json
import os
import pathlib
import subprocess
import sys
import types
import unittest
from contextlib import nullcontext
from copy import deepcopy
from unittest.mock import Mock, patch

import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import agent
from shim import DEFAULT, FIXTURES


def check(path, *flags):
    return subprocess.run([sys.executable, "-X", "utf8", str(HERE / "check_trace.py"), str(path), *flags],
                          capture_output=True, text=True)


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    path = tmp_path_factory.mktemp("local") / "trace.json"
    r = subprocess.run([sys.executable, "-X", "utf8", str(HERE / "agent.py"), "--backend", "scripted",
                        "--slow", "0", "--trigger", "chat", "--trigger-delay", "0.05", "--out", str(path)],
                       capture_output=True, text=True, env={**os.environ, "SENTRY_DSN": "", "NO_PROXY": "127.0.0.1"})
    assert r.returncode == 0, r.stderr
    return path


@pytest.fixture()
def trace(sample):
    return json.loads(sample.read_text(encoding="utf-8"))


def dump(tmp_path, trace):
    p = tmp_path / "spans.json"
    p.write_text(json.dumps(trace), encoding="utf-8")
    return p


def as_real(tmp_path, d, **over):
    tid = d["spans"][0]["trace_id"]
    for s in d["spans"]:
        a = s["attributes"]
        for k in ("gen_ai.request.model", "gen_ai.response.model"):
            if k in a:
                a[k] = "example-model"
    d.update(backend="api", dsn_configured=True, model="example-model", usage_source="provider",
             trace_id=tid, trace_url=f"https://example.sentry.io/explore/traces/trace/{tid}/")
    d.update(over)
    return dump(tmp_path, d)


def test_scripted_trace_is_not_publishable(sample, trace):
    assert trace["usage_source"] == "estimate"
    assert trace["trace_id"] == trace["spans"][0]["trace_id"]
    assert trace["trace_url"] is None
    r = check(sample, "--publishable")
    assert r.returncode == 1
    assert "usage is not provider-reported" in r.stdout


def test_provider_label_and_url_without_native_responses_are_insufficient(tmp_path, trace):
    r = check(as_real(tmp_path, trace), "--publishable")
    assert r.returncode == 1 and "native" in r.stdout


def test_trace_url_must_point_at_this_trace(tmp_path, trace):
    url = "https://example.sentry.io/explore/traces/trace/0000/?id=" + trace["trace_id"]
    r = check(as_real(tmp_path, trace, trace_url=url), "--publishable")
    assert r.returncode == 1
    assert "trace_url" in r.stdout


def test_stub_model_name_is_not_publishable(tmp_path, trace):
    as_real(tmp_path, trace)
    chat = next(s["attributes"] for s in trace["spans"] if s["attributes"]["sentry.op"] == "gen_ai.chat")
    chat["gen_ai.response.model"] = "stub-scripted"
    r = check(dump(tmp_path, trace), "--publishable")
    assert r.returncode == 1
    assert "model" in r.stdout


def test_old_runs_pass_shape_check_but_cannot_supply_results(tmp_path, trace):
    trace.pop("proof_version")
    next(s["attributes"] for s in trace["spans"] if s["is_segment"]).pop("fixture.proof_version")
    p = as_real(tmp_path, trace)
    r = check(p)
    assert r.returncode == 0, r.stdout
    assert "publishable=no" in r.stdout
    assert check(p, "--publishable").returncode == 1


@pytest.mark.parametrize("key,value", [("fixture.timeout_s", None), ("fixture.timeout_s", float("inf")),
                                       ("inference.timeout_s", 0), ("inference.timeout_s", True),
                                       ("fixture.wasmtime_source", "elsewhere"), ("fixture.wasmtime_version", "unknown"),
                                       ("fixture.python_wasm_sha256", "x")])
def test_v4_root_must_pin_timeouts_and_runtime(tmp_path, trace, key, value):
    root = next(s["attributes"] for s in trace["spans"] if s["is_segment"])
    assert trace["proof_version"] == root["fixture.proof_version"] == 4
    if value is None:
        del root[key]
    else:
        root[key] = value
    r = check(dump(tmp_path, trace))
    assert r.returncode == 1 and key.split(".")[-1] in r.stdout, r.stdout
    # traces recorded before v4 stay checkable as they were
    trace["proof_version"] = root["fixture.proof_version"] = 3
    assert check(dump(tmp_path, trace)).returncode == 0


def test_green_stale_test_before_first_corrected_request(sample, trace):
    r = check(sample)
    assert r.returncode == 0, r.stdout
    root = next(s["attributes"] for s in trace["spans"] if s["is_segment"])
    assert root["interjection.arrival_phase"] == "chat"
    assert root["fixture.pre_state"] == "a_only"
    assert root["interjection.outcome"] == "redirected"
    stale = next(s for s in trace["spans"] if s["attributes"].get("interjection.stale_instruction"))
    marked = next(s for s in trace["spans"] if s["attributes"].get("interjection.first_request"))
    assert stale["attributes"]["test.outcome"] == "passed"
    assert stale["end_timestamp"] <= marked["start_timestamp"] + .002


def test_relabelled_stale_execution_is_not_a_v2_trace(tmp_path, trace):
    for s in trace["spans"]:
        if "agent.variant" in s["attributes"]:
            s["attributes"]["agent.variant"] = "v2-check-before-tool"
    r = check(dump(tmp_path, trace))
    assert r.returncode == 1 and "v2 executed" in r.stdout, r.stdout


def test_pending_correction_cancels_every_remaining_call_in_order():
    fixture = FIXTURES[DEFAULT]
    usage = types.SimpleNamespace(input_tokens=1, output_tokens=1)

    def call(cid, name, args):
        block = Mock(type="tool_use", id=cid, input=args)
        block.name = name
        return block

    batch = [call("a", "write_file", {"path": "util.py", "content": fixture.old}),
             call("b", "write_file", {"path": "util.py", "content": "bad"}),
             call("c", "run_tests", {})]
    client = Mock()
    client.messages.create.side_effect = [types.SimpleNamespace(content=blocks, usage=usage)
                                          for blocks in (batch, [])]
    with patch.object(agent.sentry_sdk, "ai", create=True), patch.object(agent.sentry_sdk, "start_span"), \
            patch.object(agent, "run_tool", return_value="ok") as run_tool:
        agent.run(client, "local", 0, "write_file", 0, fixture, variant="v2")
    assert run_tool.call_count == 1
    assert run_tool.call_args.args[2] == batch[0].input
    messages = client.messages.create.call_args.kwargs["messages"]
    assert messages[3] == {"role": "user", "content": fixture.message}
    results = messages[2]["content"]
    assert [r["tool_use_id"] for r in results] == ["a", "b", "c"]
    assert results[0]["content"] == "ok"
    assert all(r["is_error"] and r["content"] == "cancelled" for r in results[1:])


@pytest.fixture(scope="module")
def v2_sample(tmp_path_factory):
    path = tmp_path_factory.mktemp("v2") / "trace.json"
    r = subprocess.run([sys.executable, "-X", "utf8", str(HERE / "agent.py"), "--backend", "scripted",
                        "--variant", "v2", "--slow", "0", "--trigger", "chat", "--trigger-delay", "0.05",
                        "--out", str(path)], capture_output=True, text=True,
                       env={**os.environ, "SENTRY_DSN": "", "NO_PROXY": "127.0.0.1"})
    assert r.returncode == 0, r.stderr
    return path


def test_skipped_test_has_a_receipt_but_no_execution(v2_sample):
    r = check(v2_sample)
    assert r.returncode == 0 and "publishable=no" in r.stdout, r.stdout
    spans = json.loads(v2_sample.read_text(encoding="utf-8"))["spans"]
    root = next(s["attributes"] for s in spans if s["is_segment"])
    assert root["interjection.outcome"] == "redirected" and root["task.success"]
    assert root["interjection.cancelled_count"] == 1
    skipped, = [s["attributes"] for s in spans if s["attributes"]["sentry.op"] == "interjection.cancelled"]
    assert skipped["gen_ai.tool.name"] == "run_tests"
    assert "test.outcome" not in skipped and "tool.simulated_delay_ms" not in skipped
    assert not any(s["attributes"].get("interjection.stale_instruction") for s in spans)
    cid = skipped["gen_ai.tool.call.id"]
    assert not any(s["attributes"]["sentry.op"] == "gen_ai.execute_tool" and
                   s["attributes"]["gen_ai.tool.call.id"] == cid for s in spans)
    assert json.loads(root["interjection.cancelled_results"]) == [
        {"type": "tool_result", "tool_use_id": cid, "content": "cancelled", "is_error": True}]
    assert check(v2_sample, "--publishable").returncode == 1


@pytest.mark.parametrize("damage", ["lost", "tested", "write", "time", "id", "result", "v1", "count"])
def test_reject_bad_cancellation(v2_sample, tmp_path, damage):
    trace = json.loads(v2_sample.read_text(encoding="utf-8"))
    spans = trace["spans"]
    root = next(s["attributes"] for s in spans if s["is_segment"])
    skip = next(s for s in spans if s["attributes"]["sentry.op"] == "interjection.cancelled")
    a = skip["attributes"]
    if damage == "lost":
        spans.remove(skip)
    elif damage == "tested":
        a["test.exit_code"] = 0
    elif damage == "write":
        a["fixture.write_ns"] = 1234
    elif damage == "time":
        a["agent.dispatch_ns"] = root["interjection.sent_ns"] - 1
    elif damage == "id":
        a["gen_ai.tool.call.id"] = "someone-else"
    elif damage == "result":
        root["interjection.cancelled_results"] = "[]"
    elif damage == "count":
        root["interjection.cancelled_count"] = 0
    else:
        for s in spans:
            if "agent.variant" in s["attributes"]:
                s["attributes"]["agent.variant"] = "v1-drain-between-turns"
    r = check(dump(tmp_path, trace))
    assert r.returncode == 1 and "FAIL:" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("damage", ["replace_all", "remove_all", "spills_over", "tool_time", "error_type"])
def test_cancellation_agrees_with_later_requests_and_clock(v2_sample, tmp_path, damage):
    trace = json.loads(v2_sample.read_text(encoding="utf-8"))
    spans = trace["spans"]
    root = next(s["attributes"] for s in spans if s["is_segment"])
    skip = next(s for s in spans if s["attributes"]["sentry.op"] == "interjection.cancelled")
    chat = [s["attributes"] for s in spans if s["attributes"]["sentry.op"] == "gen_ai.chat"]
    caller = chat[skip["attributes"]["agent.turn"] - 1]
    if damage == "replace_all":
        cid = skip["attributes"]["gen_ai.tool.call.id"]
        skip["attributes"]["gen_ai.tool.call.id"] = "other"
        for a, key in [(caller, "gen_ai.response.tool_calls"), (root, "interjection.cancelled_results")]:
            a[key] = a[key].replace(cid, "other")
    elif damage == "remove_all":
        spans.remove(skip)
        root.pop("interjection.cancelled_results")
        root["interjection.cancelled_count"] = 0
        caller.pop("gen_ai.response.tool_calls")
    elif damage == "spills_over":
        skip["end_timestamp"] += 5
    elif damage == "tool_time":
        wait = next(s["attributes"] for s in spans if s["attributes"]["sentry.op"] == "interjection.wait")
        for a in (root, wait):
            a["interjection.tool_ms"] = a["interjection.chat_ms"]
            a["interjection.chat_ms"] = 0
    else:
        receipts = json.loads(root["interjection.cancelled_results"])
        receipts[0]["is_error"] = 1
        root["interjection.cancelled_results"] = json.dumps(receipts)
    r = check(dump(tmp_path, trace))
    assert r.returncode == 1 and "FAIL:" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("damage,reason", [
    ("already_b", "first changed target"),
    ("other_file", "non-target"),
    ("identical", "identical rewrite"),
    ("late", "first changed target"),
    ("missing", "first changed target"),
    ("marker_only", "complete correction"),
    ("wrong_id", "tool ID"),
    ("pre_revision", "pre-send state"),
    ("duration", "redirect time"),
    ("pair", "inconsistent experiment.pair_id"),
    ("drop_tool", "tool ID sequence"),
    ("exit_code", "test outcome"),
    ("phase", "arrival phase"),
    ("shift_wait", "wait start"),
    ("stale", "missing stale flag"),
    ("token_total", "invalid chat token total"),
])
def test_inconsistent_proof_is_rejected(tmp_path, trace, damage, reason):
    spans = trace["spans"]
    root = next(s["attributes"] for s in spans if s["is_segment"])
    chats = sorted((s for s in spans if s["attributes"]["sentry.op"] == "gen_ai.chat"),
                   key=lambda s: s["start_timestamp"])
    old, new = [s for s in spans if s["attributes"].get("gen_ai.tool.name") == "write_file"]
    before, after = old["attributes"], new["attributes"]
    if damage == "already_b":
        before.update({"fixture.passes_a": False, "fixture.passes_b": True})
        root["fixture.pre_state"] = "b_only"
    elif damage in ("other_file", "identical"):
        args = json.loads(after["gen_ai.tool.call.arguments"])
        if damage == "other_file":
            args["path"] = "notes.txt"
        else:
            args["content"] = FIXTURES[DEFAULT].old
            after["fixture.changed"] = False
        after["gen_ai.tool.call.arguments"] = json.dumps(args)
        caller = chats[after["agent.turn"] - 1]["attributes"]
        calls = json.loads(caller["gen_ai.response.tool_calls"])
        calls[0]["input"] = args
        caller["gen_ai.response.tool_calls"] = json.dumps(calls)
    elif damage in ("late", "missing"):
        if damage == "late":
            late = deepcopy(new)
            late["span_id"] = "123456789abcdef0"
            late["start_timestamp"] += .001
            late["end_timestamp"] += .001
            late["attributes"]["fixture.revision"] = 3
            late["attributes"]["fixture.write_ns"] += 1000000
            late["attributes"]["fixture.changed"] = False
            late["attributes"].pop("interjection.first_tool_after")
            spans.append(late)
        else:
            root["interjection.outcome"] = "action_no_redirect"
            root.pop("interjection.redirect_ms")
        after.pop("interjection.redirected")
        after.pop("interjection.redirect_ms")
    elif damage == "marker_only":
        m = next(s["attributes"] for s in chats if s["attributes"].get("interjection.first_request"))
        m["gen_ai.request.messages"] = json.dumps([{"role": "user", "content": "[interjection]"}])
    elif damage == "wrong_id":
        after["gen_ai.tool.call.id"] = "wrong"
    elif damage == "pre_revision":
        root["fixture.pre_revision"] = 0
    elif damage == "duration":
        root["interjection.redirect_ms"] += 10
    elif damage == "pair":
        before["experiment.pair_id"] = "different"
    elif damage == "phase":
        root["interjection.arrival_phase"] = "tool"
    elif damage == "token_total":
        chats[0]["attributes"]["gen_ai.usage.total_tokens"] += 1
    elif damage == "shift_wait":
        wait = next(s for s in spans if s["attributes"]["sentry.op"] == "interjection.wait")
        wait["start_timestamp"] += 5
        wait["end_timestamp"] += 5
    else:
        old_test = next(s for s in spans if s["attributes"].get("interjection.stale_instruction"))
        if damage == "drop_tool":
            spans.remove(old_test)
        elif damage == "exit_code":
            old_test["attributes"]["test.exit_code"] = 1
        elif damage == "stale":
            old_test["attributes"].pop("interjection.stale_instruction")
    r = check(dump(tmp_path, trace))
    assert r.returncode == 1 and reason in r.stdout, r.stdout + r.stderr


def test_marker_in_an_assistant_message_is_not_delivery(tmp_path, trace):
    first = next(s["attributes"] for s in trace["spans"] if s["attributes"]["sentry.op"] == "gen_ai.chat")
    first["gen_ai.request.messages"] = json.dumps([{"role": "assistant", "content": FIXTURES[DEFAULT].message}])
    r = check(dump(tmp_path, trace))
    assert r.returncode == 0, r.stdout


@pytest.mark.parametrize("start", ["initial", "new", "old"])
def test_only_the_first_actual_flip_counts(tmp_path, start):
    fixture = FIXTURES[DEFAULT]
    path = tmp_path / "util.py"
    path.write_text(fixture.initial, encoding="utf-8")
    ij = agent.Interjection(fixture)
    t0 = agent.time.perf_counter()
    ij.write_target(path, getattr(fixture, start), Mock(), t0)
    ij.schedule(0)
    assert ij.drain() == fixture.message
    agent.run_tool(tmp_path, "write_file", {"path": "other.py", "content": fixture.new}, 0, Mock(), ij, t0)
    assert ij.revision == 1 and ij.redirect is None
    ij.write_target(path, fixture.new, Mock(), t0)
    first = ij.redirect
    assert (first is not None) == (start == "old")
    ij.write_target(path, fixture.new + "# same behavior", Mock(), t0)
    assert ij.redirect == first


@pytest.mark.parametrize("trigger,delay,edits,outcome,success", [
    ("chat", 0, ["old"], "sent_not_delivered", False),
    ("write_file", 0, ["old"], "delivered_no_action", False),
    ("write_file", 0, ["old", "new"], "action_no_redirect", True),
    ("chat", 0, ["new", "new"], "not_triggered", False),
    ("chat", 0, ["old", "old", "new", "old"], "redirected", False),
    ("chat", 0, ["old", "new", "new"], "action_no_redirect", True),
    ("write_file", -1, ["old"], "not_triggered", True),
])
def test_final_success_is_separate_from_redirect(trigger, delay, edits, outcome, success):
    fixture = FIXTURES[DEFAULT]
    usage = types.SimpleNamespace(input_tokens=1, output_tokens=1)
    responses = []
    for i, edit in enumerate(edits):
        block = Mock(type="tool_use", id=str(i), input={"path": "util.py", "content": getattr(fixture, edit)})
        block.name = "write_file"
        responses.append(types.SimpleNamespace(content=[block], usage=usage))
    responses.append(types.SimpleNamespace(content=[], usage=usage))
    client = Mock()
    client.messages.create.side_effect = responses
    attrs = {}
    root = Mock()
    root.set_attribute.side_effect = attrs.__setitem__
    root.set_attributes.side_effect = attrs.update
    spans = [nullcontext(root)] + [nullcontext(Mock()) for _ in edits] + [Mock()]
    with patch.object(agent.sentry_sdk, "ai", create=True), patch.object(agent.sentry_sdk, "start_span", side_effect=spans):
        agent.run(client, "local", 0, trigger, delay, fixture)
    assert attrs["interjection.outcome"] == outcome
    assert attrs["task.success"] is success


class TestFixtures(unittest.TestCase):
    def test_each_task_distinguishes_both_contracts(self):
        self.assertEqual(DEFAULT, "slugify-underscore")
        self.assertEqual(len(FIXTURES), 6)
        for key, f in FIXTURES.items():
            with self.subTest(fixture=key):
                self.assertEqual(key, f.id)
                self.assertGreaterEqual(len(f.hidden), 3)
                self.assertTrue(all(a != b for _, a, b in f.hidden))
                self.assertEqual(f.evaluate(f.initial), (False, False, False))
                self.assertEqual(f.evaluate(f.old), (True, False, True))
                self.assertEqual(f.evaluate(f.new), (False, True, True))
                self.assertEqual(f.evaluate("def broken("), (False, False, False))
                self.assertNotIn(f.correction, f.task + f.initial + f.visible)

    def test_public_test_accepts_both_versions(self):
        for f in FIXTURES.values():
            for version in ("old", "new"):
                with self.subTest(fixture=f.id, version=version):
                    module = types.ModuleType("util")
                    exec(getattr(f, version), vars(module))
                    with patch.dict(sys.modules, util=module), patch.object(sys, "path", sys.path.copy()):
                        ns = {"__file__": "tests/test_util.py"}
                        exec(f.visible, ns)
                        ns["test_basic"]()

    def test_visible_regression_invalidates_hidden_success(self):
        f = FIXTURES[DEFAULT]
        changed = f.new.replace("    return re.", "    if s == 'Hello World!': return s\n    return re.")
        self.assertEqual(f.evaluate(changed), (False, False, False))

    def test_empty_value_requires_the_right_exception(self):
        f = FIXTURES["empty-value"]
        self.assertEqual(f.evaluate(f.new.replace("ValueError", "TypeError")), (False, False, True))
        self.assertEqual(f.evaluate(f.new.replace("raise", "return")), (False, False, True))

    def test_partial_change_cannot_count_as_a_redirect(self):
        f = FIXTURES["price-rounding"]
        source = "def round_price(x):\n    return 3 if x == 2.5 else round(x)\n"
        self.assertEqual(f.evaluate(source), (False, False, True))

    def test_sorting_in_place_leaves_distinguishing_inputs_intact(self):
        f = FIXTURES["sort-order"]
        snapshot = repr(f.hidden)
        self.assertEqual(f.evaluate("def order(values):\n    values.sort()\n    return values\n"),
                         (True, False, True))
        self.assertEqual(repr(f.hidden), snapshot)

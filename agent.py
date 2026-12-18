"""Small coding agent that takes a mid-run interjection, traced with Sentry.

chat spans come from Sentry's Anthropic integration (messages.create);
invoke_agent, execute_tool and the interjection wait span are written by hand here.

    python agent.py --backend scripted            # no key, no DSN: spans land in out/
    python agent.py --backend local --endpoint http://127.0.0.1:8080 --model Qwen3.5-9B
"""
import argparse
from contextlib import ExitStack
import json
import os
import pathlib
import shutil
import re
import tempfile
import threading
import time
import uuid

import anthropic
import sentry_sdk
from sentry_sdk.transport import Transport

import shim
import native_usage

HERE = pathlib.Path(__file__).resolve().parent
AGENT = "interjection-coder"
SYSTEM = "You fix small Python repos. Use the tools. Stop when the tests pass."
# 4: the root also pins both timeouts and the hashes of the WASI runtime that judged the run
PROOF_VERSION = 4
VARIANTS = {"v1": "v1-drain-between-turns", "v2": "v2-check-before-tool"}
TOOLS = [
    {"name": "read_file", "description": "Read a file in the repo",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "write_file", "description": "Overwrite a file in the repo",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                      "required": ["path", "content"]}},
    {"name": "run_tests", "description": "Run the test suite",
     "input_schema": {"type": "object", "properties": {}}},
]

SPANS = []


class Drop(Transport):
    def capture_envelope(self, envelope):
        pass


def collector(fixture, pair_id, variant, responses=None):
    first = True
    chat_index = 0

    def keep(span, hint):
        nonlocal first, chat_index
        a = span["attributes"]
        a.pop("process.command_args", None)
        if a.get("sentry.op") == "subprocess":
            span["name"] = "Local subprocess"
        if a.get("sentry.op", "").startswith(("gen_ai.", "interjection.")):
            a.update({"agent.variant": VARIANTS[variant], "fixture.id": fixture.id, "experiment.pair_id": pair_id})
        if responses is not None and a.get("sentry.op") in ("gen_ai.chat", "gen_ai.invoke_agent"):
            a["gen_ai.provider.name"] = native_usage.PROVIDER
            if a["sentry.op"] == "gen_ai.chat" and chat_index < len(responses):
                a["inference.response_sha256"] = native_usage.digest(responses[chat_index])
                chat_index += 1
        if a.get("sentry.op") == "gen_ai.chat":
            a.setdefault("gen_ai.agent.name", AGENT)
            if first and fixture.in_request(a.get("gen_ai.request.messages")):
                a["interjection.first_request"] = True
                first = False
        SPANS.append(span)
        return span

    return keep


class Interjection:
    """One message from a side channel. Sending and timestamping happen under one lock."""

    def __init__(self, fixture):
        self.fixture = fixture
        self.states = ["neither"]
        self.pre_revision = None
        self.revision = 0
        self.redirect = None
        self.lock = threading.RLock()
        self.scheduled = False
        self.waiting = False
        self.sent = None
        self.delivered = None
        self.timer = None

    def schedule(self, delay):
        with self.lock:
            if self.scheduled:
                return
            self.scheduled = True
            if delay == 0:
                # inline, so the next tool in the same batch is provably stale
                self._send()
            else:
                self.timer = threading.Timer(delay, self._send)
                self.timer.start()

    def _send(self):
        with self.lock:
            self.sent = time.perf_counter()
            self.pre_revision = self.revision
            self.waiting = True

    def drain(self):
        with self.lock:
            if not self.waiting:
                return None
            self.waiting = False
            # client-side: the moment the text is put into the next request, not when the model reads it
            self.delivered = time.perf_counter()
            return self.fixture.message

    def dispatch(self):
        # Order admission and send under one lock. Work already admitted can finish.
        with self.lock:
            return time.perf_counter(), self.waiting

    def write_target(self, path, source, sp, t0):
        # Order the file change and the send atomically. Run the checks outside the lock.
        before = path.read_text(encoding="utf-8")
        with self.lock:
            path.write_text(source, encoding="utf-8", newline="\n")
            written = time.perf_counter()
            self.revision += 1
        current = path.read_text(encoding="utf-8")
        a, b, _ = self.fixture.evaluate(current)
        state = "a_only" if a else "b_only" if b else "neither"
        changed = before != current
        sp.set_attributes({"fixture.revision": self.revision, "fixture.changed": changed,
                           "fixture.write_ns": round((written - t0) * 1e9),
                           "fixture.passes_a": a, "fixture.passes_b": b})
        if (self.delivered is not None and self.redirect is None and changed and b and not a
                and self.states[self.pre_revision] == "a_only"
                and "b_only" not in self.states[self.pre_revision + 1:]):
            self.redirect = written
            sp.set_attributes({"interjection.redirected": True, "interjection.redirect_ms": ms(self.sent, written)})
        self.states.append(state)

    def close(self):
        if self.timer:
            self.timer.cancel()
            self.timer.join()


def make_repo(fixture):
    d = pathlib.Path(tempfile.mkdtemp(prefix="sentry-fixture-"))
    (d / "tests").mkdir()
    (d / "util.py").write_text(fixture.initial, encoding="utf-8")
    (d / "tests" / "test_util.py").write_text(fixture.visible, encoding="utf-8")
    return d


def run_tool(repo, name, args, slow_s, sp, ij, t0):
    if name in ("read_file", "write_file"):
        relative = pathlib.Path(args["path"])
        local = re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*\.py", args["path"])
        if not (local or (name == "read_file" and args["path"] in ("tests/test_util.py", "tests/test_utils.py"))):
            raise ValueError("path outside the fixture")
        if relative.is_reserved() or relative.name.lower() == "conftest.py":
            raise ValueError("reserved fixture path")
        path = (repo / relative).resolve()
        if not path.is_relative_to(repo.resolve()):
            raise ValueError("path outside the fixture")
        if name == "read_file":
            if not path.is_file():
                raise FileNotFoundError(args["path"])
            return path.read_text(encoding="utf-8")
        if path == (repo / "util.py").resolve():
            ij.write_target(path, args["content"], sp, t0)
        else:
            path.write_text(args["content"], encoding="utf-8")
        return "ok"
    if name == "run_tests":
        # stands in for a long suite; reported on the span as tool.simulated_delay_ms
        time.sleep(slow_s)
        code, output = shim.isolated.visible(ij.fixture, (repo / "util.py").read_text(encoding="utf-8"))
        # a failing assertion is a test result, not a broken tool
        sp.set_attribute("test.exit_code", code)
        sp.set_attribute("test.outcome", "passed" if code == 0 else "failed")
        return output[-1500:]
    raise ValueError(f"unknown tool {name}")


def ms(a, b):
    return round((b - a) * 1000)


def overlap(start, end, lo, hi):
    return max(0.0, min(end, hi) - max(start, lo))


def run(client, model, slow_s, trigger, trigger_delay, fixture, variant="v1"):
    repo = make_repo(fixture)
    ij = Interjection(fixture)
    try:
        return run_in_fixture(client, model, slow_s, trigger, trigger_delay, fixture, variant, repo, ij)
    finally:
        ij.close()
        shutil.rmtree(repo)


def run_in_fixture(client, model, slow_s, trigger, trigger_delay, fixture, variant, repo, ij):
    messages = [{"role": "user", "content": fixture.task}]
    chats = []         # one per model call: start, end, in, out, heard
    ops = []           # (kind, start, end) for wait attribution
    stale_batches = set()
    cancelled = set()
    first_tool = None
    conv = f"run-{uuid.uuid4().hex[:12]}"
    sentry_sdk.ai.set_conversation_id(conv)

    with sentry_sdk.start_span(name=f"invoke_agent {AGENT}", attributes={
        "sentry.op": "gen_ai.invoke_agent",
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": AGENT,
        "gen_ai.provider.name": "anthropic",
        "gen_ai.request.model": model,
        "gen_ai.system_instructions": json.dumps([{"type": "text", "content": SYSTEM}]),
        "gen_ai.input.messages": json.dumps([{"role": "user", "parts": [{"type": "text", "content": fixture.task}]}]),
        "gen_ai.tool.definitions": json.dumps(TOOLS),
        "agent.variant": VARIANTS[variant],
        "fixture.id": fixture.id,
        "fixture.proof_version": PROOF_VERSION,
        "fixture.runtime": shim.isolated.RUNTIME,
        "experiment.trigger": trigger,
        "experiment.trigger_delay_ms": round(trigger_delay * 1000),
        "experiment.slow_ms": round(slow_s * 1000),
        "inference.timeout_s": native_usage.MODEL_TIMEOUT_S,
        **shim.isolated.provenance(),
    }) as root:
        # taken after the span opens: check_trace measures offsets from the root start with a 50 ms bar
        t0, wall0 = time.perf_counter(), time.time()
        final = ""
        for turn in range(1, 16):
            text = ij.drain()
            if text:
                if cancelled:
                    # The SDK omits tool_result blocks from gen_ai.request.messages.
                    receipts = [r for r in messages[-1]["content"] if r["tool_use_id"] in cancelled]
                    root.set_attribute("interjection.cancelled_results", json.dumps(receipts))
                messages.append({"role": "user", "content": text})
            cs = time.perf_counter()
            if trigger == "chat" and trigger_delay >= 0 and ij.states[-1] == "a_only":
                ij.schedule(trigger_delay)
            resp = client.messages.create(model=model, max_tokens=1500, system=SYSTEM, tools=TOOLS,
                                          messages=messages)
            ce = time.perf_counter()
            u = resp.usage
            # same sum the Sentry integration reports as gen_ai.usage.input_tokens
            total_in = u.input_tokens + (getattr(u, "cache_read_input_tokens", 0) or 0) + \
                (getattr(u, "cache_creation_input_tokens", 0) or 0)
            chats.append({"start": cs, "end": ce, "in": total_in, "out": u.output_tokens,
                          "heard": ij.delivered is not None})
            ops.append(("chat", cs, ce))
            messages.append({"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in resp.content]})
            calls = [b for b in resp.content if b.type == "tool_use"]
            if not calls:
                final = "".join(b.text for b in resp.content if b.type == "text")
                break
            results = []
            for c in calls:
                ts, pending = ij.dispatch()
                call = {"gen_ai.tool.name": c.name, "gen_ai.tool.call.id": c.id,
                        "gen_ai.tool.call.arguments": json.dumps(c.input),
                        "agent.turn": turn, "agent.dispatch_ns": round((ts - t0) * 1e9)}
                if variant == "v2" and pending:
                    with sentry_sdk.start_span(name=f"cancelled {c.name}", attributes={
                        **call, "sentry.op": "interjection.cancelled", "gen_ai.tool.call.result": "cancelled",
                    }):
                        cancelled.add(c.id)
                        results.append({"type": "tool_result", "tool_use_id": c.id,
                                        "content": "cancelled", "is_error": True})
                    continue
                with sentry_sdk.start_span(name=f"execute_tool {c.name}", attributes={
                    **call,
                    "sentry.op": "gen_ai.execute_tool",
                    "gen_ai.operation.name": "execute_tool",
                    "gen_ai.agent.name": AGENT,
                    "gen_ai.tool.description": next((t["description"] for t in TOOLS if t["name"] == c.name),
                                                    "Unknown tool"),
                }) as sp:
                    heard = ij.delivered is not None
                    if heard and first_tool is None:
                        first_tool = ts
                        sp.set_attribute("interjection.first_tool_after", True)
                        sp.set_attribute("interjection.sent_to_tool_ms", ms(ij.sent, ts))
                    if c.name == trigger and trigger_delay >= 0:
                        ij.schedule(trigger_delay)
                    if c.name == "run_tests":
                        sp.set_attribute("tool.simulated_delay_ms", round(slow_s * 1000))
                    err = None
                    try:
                        out = run_tool(repo, c.name, c.input, slow_s, sp, ij, t0)
                    except shim.isolated.WorkerError:
                        raise
                    except Exception as e:
                        err = e
                        out = f"{type(e).__name__}: {e}"
                        sp.status = "error"
                        sp.set_attribute("error.type", type(e).__name__)
                        sp.set_attribute("sentry.status.message", out[:200])
                    te = time.perf_counter()
                    ops.append(("tool", ts, te))
                    sp.set_attribute("gen_ai.tool.call.result", out[:2000])
                    sent = ij.sent
                    if sent is not None and not heard and sent <= te:
                        sp.set_attribute("interjection.pending_ms", ms(max(ts, sent), te))
                        if not pending:
                            sp.set_attribute("interjection.arrived_during", True)
                            sp.set_attribute("interjection.arrived_offset_ms", ms(ts, sent))
                        else:
                            sp.set_attribute("interjection.stale_instruction", True)
                            stale_batches.add(len(chats))
                results.append({"type": "tool_result", "tool_use_id": c.id, "content": out,
                                **({"is_error": True} if err else {})})
            messages.append({"role": "user", "content": results})

        ij.close()
        end = time.perf_counter()
        sent, delivered = ij.sent, ij.delivered
        redirect = ij.redirect
        a_ok, b_ok, basic = fixture.evaluate((repo / "util.py").read_text(encoding="utf-8"))
        if sent is None:
            outcome = "not_triggered"
        elif delivered is None:
            outcome = "sent_not_delivered"
        elif first_tool is None:
            outcome = "delivered_no_action"
        elif redirect is None:
            outcome = "action_no_redirect"
        else:
            outcome = "redirected"
        root.set_attribute("interjection.outcome", outcome)
        root.set_attribute("interjection.cancelled_count", len(cancelled))
        root.set_attributes({"fixture.final_state": "a_only" if a_ok else "b_only" if b_ok else "neither",
                             "fixture.basic": basic,
                             "task.success": bool(basic and (a_ok if sent is None else delivered is not None and b_ok))})
        root.set_attribute("gen_ai.output.messages",
                           json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": final}]}]))
        root.set_attribute("agent.turns", len(chats))
        root.set_attribute("agent.input_tokens", sum(c["in"] for c in chats))
        root.set_attribute("agent.output_tokens", sum(c["out"] for c in chats))
        if sent is not None:
            phase = next((k for k, start, stop in ops if start <= sent <= stop), "other")
            root.set_attributes({"fixture.pre_revision": ij.pre_revision, "fixture.pre_state": ij.states[ij.pre_revision],
                                 "interjection.sent_ns": round((sent - t0) * 1e9),
                                 "interjection.arrival_phase": phase})
            hi = delivered if delivered is not None else end
            chat_s = sum(overlap(s, e, sent, hi) for k, s, e in ops if k == "chat")
            tool_s = sum(overlap(s, e, sent, hi) for k, s, e in ops if k == "tool")
            split = {"interjection.wait_ms": ms(sent, hi), "interjection.chat_ms": round(chat_s * 1000),
                     "interjection.tool_ms": round(tool_s * 1000),
                     "interjection.other_ms": round((hi - sent - chat_s - tool_s) * 1000)}
            # full output of calls that ended after the send without seeing it: an upper bound on stale output
            stale_out = sum(c["out"] for c in chats if not c["heard"] and c["end"] > sent)
            # exploratory only: context growth of batches holding a stale tool, times the calls that re-read it
            proxy = 0
            for i in stale_batches:
                if 0 < i < len(chats):
                    proxy += max(0, chats[i]["in"] - chats[i - 1]["in"] - chats[i - 1]["out"]) * (len(chats) - i)
            root.set_attributes({"interjection.sent_ms": ms(t0, sent), **split,
                                 "interjection.stale_output_tokens": stale_out,
                                 "interjection.context_growth_proxy_tokens": proxy})
            w = sentry_sdk.start_span(name="interjection waiting for next model request", parent_span=root,
                                      active=False, start_timestamp=wall0 + (sent - t0),
                                      attributes={"sentry.op": "interjection.wait", "interjection.outcome": outcome,
                                                  **split})
            w.end(end_timestamp=wall0 + (hi - t0))
        if delivered is not None:
            root.set_attribute("interjection.delivered_ns", round((delivered - t0) * 1e9))
            root.set_attribute("interjection.delivered_ms", ms(t0, delivered))
        if first_tool is not None:
            root.set_attribute("interjection.first_tool_ms", ms(t0, first_tool))
            root.set_attribute("interjection.sent_to_tool_ms", ms(sent, first_tool))
        if redirect is not None:
            root.set_attribute("interjection.redirect_ms", ms(sent, redirect))
    return final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["scripted", "local"], default="scripted")
    ap.add_argument("--endpoint", type=native_usage.endpoint)
    ap.add_argument("--model", help="for local, match llama-server --alias")
    ap.add_argument("--fixture", choices=shim.FIXTURES, default=shim.DEFAULT)
    ap.add_argument("--variant", choices=VARIANTS, default="v1")
    ap.add_argument("--pair-id", help="use the same ID on both runs of a matched pair")
    ap.add_argument("--slow", type=float, default=2.0, help="seconds added to run_tests; 0 for the bare suite")
    ap.add_argument("--trigger", choices=["write_file", "read_file", "run_tests", "chat"], default="write_file",
                    help="first named tool, or first chat after an A-only write")
    ap.add_argument("--trigger-delay", type=float, default=0.05, help="negative: never interject")
    ap.add_argument("--out", default=str(HERE / "out" / "spans.json"))
    a = ap.parse_args()
    fixture = shim.FIXTURES[a.fixture]
    local = a.backend == "local"
    if local and (not a.endpoint or not (a.model or "").strip()):
        ap.error("local requires --endpoint and --model")
    if not local and a.endpoint:
        ap.error("--endpoint requires --backend local")
    out = pathlib.Path(a.out)
    if local and out.exists():
        ap.error("use a new --out for each local attempt")
    out.parent.mkdir(parents=True, exist_ok=True)
    responses = [] if local else None

    dsn = os.environ.get("SENTRY_DSN")
    org = os.environ.get("SENTRY_ORG")
    if dsn and not re.fullmatch(r"[a-z0-9-]+", org or ""):
        ap.error("set a valid SENTRY_ORG slug with SENTRY_DSN")
    sentry_sdk.init(
        dsn=dsn or "http://local@127.0.0.1:9/1",
        transport=None if dsn else Drop,
        traces_sample_rate=1.0,
        data_collection={"stack_frame_variables": False, "frame_context_lines": 0},
        before_send=lambda event, hint: None,
        before_send_span=collector(fixture, a.pair_id or f"unpaired-{uuid.uuid4().hex[:12]}", a.variant, responses),
        environment=a.backend,
        server_name="local",
    )
    with ExitStack() as stack:
        if local:
            model = a.model
            journal = stack.enter_context(native_usage.journal_path(out).open("x", encoding="utf-8"))
            client = native_usage.local_client(a.endpoint, model, responses, journal)
        else:
            _, url = shim.start(a.backend, fixture, separate_tests=a.trigger == "chat")
            client = anthropic.Anthropic(api_key="shim", base_url=url, max_retries=0, timeout=native_usage.MODEL_TIMEOUT_S)
            model = "stub-scripted"
        stack.enter_context(client)
        try:
            final = run(client, model, a.slow, a.trigger, a.trigger_delay, fixture, a.variant)
        except BaseException as exc:
            # runner.py classifies from this: the SDK rewraps our own HTTP and parsing errors as connection errors
            chain, cause = [], exc
            while cause is not None and len(chain) < 10:
                chain.append(f"{type(cause).__name__}: {cause}"[:300])
                cause = cause.__cause__ or cause.__context__
            out.with_name(out.name + ".failure.json").write_text(json.dumps({"chain": chain}), encoding="utf-8")
            raise
    sentry_sdk.flush(5)
    trace_id = next((s["trace_id"] for s in SPANS if s["is_segment"]), None)
    # a configured DSN only proves we tried; the URL is what gets opened and screenshotted as proof it landed
    trace_url = f"https://{org}.sentry.io/explore/traces/trace/{trace_id}/" if dsn and trace_id else None
    out.write_text(json.dumps({"proof_version": PROOF_VERSION, "backend": a.backend, "model": model, "dsn_configured": bool(dsn),
                               "usage_source": "provider" if responses else "estimate",
                               **({"native_responses": responses, "endpoint": a.endpoint} if local else {}),
                               "trace_id": trace_id, "trace_url": trace_url,
                               "sentry_sdk": sentry_sdk.VERSION, "final": final, "spans": SPANS},
                              indent=1, default=str), encoding="utf-8")
    print(f"{len(SPANS)} spans -> {out}")


if __name__ == "__main__":
    main()

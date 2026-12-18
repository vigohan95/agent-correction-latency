"""Print the span tree from out/spans*.json and fail if it is not the shape Sentry's agent views need.

Every run is checked, including ones where the interjection never landed or changed nothing;
the outcome is printed so failed runs stay in the experiment table.
"""
import json
import math
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

from shim import FIXTURES
import native_usage
import isolated

d = json.load(open(sys.argv[1], encoding="utf-8"))
spans = sorted(d["spans"], key=lambda s: s["start_timestamp"])
kids = {}
for s in spans:
    kids.setdefault(s.get("parent_span_id"), []).append(s)
root = next(s for s in spans if s["is_segment"])
t0 = root["start_timestamp"]
SHOW = ("gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens", "error.type", "test.outcome", "task.success",
        "fixture.passes_a", "fixture.passes_b", "agent.turns", "agent.input_tokens", "agent.output_tokens")


def op(s):
    return str(s["attributes"].get("sentry.op"))


def show(s, depth):
    a = s["attributes"]
    extra = {k: v for k, v in a.items() if k.startswith(("interjection.", "fixture.")) or k in SHOW
             or k == "gen_ai.tool.call.id"}
    print(f"{'  ' * depth}{round((s['start_timestamp'] - t0) * 1000):>5}ms +{round((s['end_timestamp'] - s['start_timestamp']) * 1000):>4}ms "
          f"[{op(s)}] {s['name']} status={s['status']} {json.dumps(extra) if extra else ''}")
    for k in kids.get(s["span_id"], []):
        if op(k).startswith(("gen_ai.", "interjection.")):
            show(k, depth + 1)


print(f"backend={d['backend']} model={d['model']} sdk={d['sentry_sdk']} dsn_configured={d.get('dsn_configured')}"
      f" trace={root['trace_id']}")
show(root, 0)

ra = root["attributes"]
chat = [s for s in spans if op(s) == "gen_ai.chat"]
tool = [s for s in spans if op(s) == "gen_ai.execute_tool"]
cancelled = [s for s in spans if op(s) == "interjection.cancelled"]
decisions = [s for s in spans if op(s) in ("gen_ai.execute_tool", "interjection.cancelled")]
wait = [s for s in spans if op(s) == "interjection.wait"]
bad = []


def need(ok, what):
    if not ok:
        bad.append(what)


def after_delivery(t):
    if not marked:
        return False
    # SDK end times can overlap the next start by a clock tick on Windows.
    return t["attributes"].get("agent.turn", 0) >= chat.index(marked[0]) + 1


def verify_dispatch(calls_by_turn):
    v2 = ra["agent.variant"] == "v2-check-before-tool"
    need(v2 or ra["agent.variant"] == "v1-drain-between-turns", "unknown variant")
    sent = ra.get("interjection.sent_ns")
    delivered = ra.get("interjection.delivered_ns")
    need((sent is not None) == (rank >= 1) and (delivered is not None) == (rank >= 2),
         "dispatch clock inconsistent with outcome")
    if delivered is not None:
        need(delivered >= sent and abs(delivered / 1e6 - ra["interjection.delivered_ms"]) <= .501,
             "inconsistent delivery times")
    need(ra["interjection.cancelled_count"] == len(cancelled), "wrong cancellation count")
    # The next request independently records the tool_use blocks, even for a skipped call.
    history = []
    for c, calls in zip(chat, calls_by_turn):
        messages = json.loads(c["attributes"]["gen_ai.request.messages"])
        seen = [b for m in messages if m["role"] == "assistant" and isinstance(m["content"], list)
                for b in m["content"] if b["type"] == "tool_use"]
        need(seen == history, "prior tool calls differ from request history")
        history.extend(calls)
    pending_times = [s["attributes"]["interjection.pending_ms"] for s in tool
                     if "interjection.pending_ms" in s["attributes"]]
    need(abs(sum(pending_times) - ra.get("interjection.tool_ms", 0)) <= len(pending_times) // 2,
         "tool wait differs from individual pending intervals")
    receipts = []
    previous = -1
    for t in decisions:
        a = t["attributes"]
        stamp = a["agent.dispatch_ns"]
        need(stamp > previous and abs((t["start_timestamp"] - t0) * 1e9 - stamp) <= 5e7,
             "dispatch out of order or outside span")
        previous = stamp
        turn = a["agent.turn"]
        limit = chat[turn]["start_timestamp"] if turn < len(chat) else root["end_timestamp"]
        need(t["start_timestamp"] <= t["end_timestamp"] <= limit + .002,
             "decision span ends outside its turn")
        need(after_delivery(t) == (delivered is not None and stamp >= delivered),
             "dispatch differs from request order")
        pending = sent is not None and sent <= stamp and not after_delivery(t)
        if op(t) == "interjection.cancelled":
            need(v2 and pending, "cancelled outside v2 pending interval")
            need(t["status"] == "ok" and a["gen_ai.tool.call.result"] == "cancelled",
                 "invalid cancellation result")
            need(not any(k.startswith(("test.", "tool.", "interjection.", "error.")) or
                         (k.startswith("fixture.") and k != "fixture.id") or k == "gen_ai.operation.name"
                         for k in a), "cancelled tool carries execution evidence")
            if marked:
                need(a["agent.turn"] == chat.index(marked[0]), "cancelled batch not immediately acknowledged")
            receipts.append({"type": "tool_result", "tool_use_id": a["gen_ai.tool.call.id"],
                             "content": "cancelled", "is_error": True})
        else:
            need(not (v2 and pending), "v2 executed a pending call")
            need(a.get("interjection.stale_instruction", False) is pending, "missing stale flag or wrong timing")
    if receipts and marked:
        actual = json.loads(ra["interjection.cancelled_results"])
        need(actual == receipts and all(r["is_error"] is True for r in actual),
             "cancelled results differ from calls")
    else:
        need("interjection.cancelled_results" not in ra, "unexpected cancellation receipts")


def verify_writes(fixture):
    # Never execute source from a trace. Replay the ordering and check the recorded test results.
    revisions = []
    previous = fixture.initial
    calls_by_turn = [json.loads(c["attributes"].get("gen_ai.response.tool_calls", "[]")) for c in chat]
    if d.get("proof_version") in (3, 4):
        verify_dispatch(calls_by_turn)
    expected_ids = [(n, c["id"]) for n, calls in enumerate(calls_by_turn, 1) for c in calls]
    actual_ids = [(t["attributes"]["agent.turn"], t["attributes"]["gen_ai.tool.call.id"]) for t in decisions]
    need(actual_ids == expected_ids, "tool ID sequence differs from the chat responses")
    need(len({cid for _, cid in actual_ids}) == len(actual_ids), "duplicate tool ID")
    for t in decisions:
        a = t["attributes"]
        turn = a["agent.turn"]
        if not 1 <= turn <= len(chat):
            bad.append("tool has no corresponding chat")
            continue
        caller = chat[turn - 1]
        calls = calls_by_turn[turn - 1]
        args = json.loads(a["gen_ai.tool.call.arguments"])
        need(any(c["id"] == a["gen_ai.tool.call.id"] and c["name"] == a["gen_ai.tool.name"]
                 and c["input"] == args for c in calls), "tool ID, name or input differs from the chat response")
        need(caller["end_timestamp"] <= t["start_timestamp"] + .002, "tool starts before the response")
        if op(t) == "interjection.cancelled":
            continue
        if a["gen_ai.tool.name"] == "run_tests" and t["status"] == "ok":
            expected_result = "passed" if a["test.exit_code"] == 0 else "failed"
            need(a["test.outcome"] == expected_result, "test outcome disagrees with exit code")
            need(a["tool.simulated_delay_ms"] == ra["experiment.slow_ms"], "test delay differs from root")
        target = (a["gen_ai.tool.name"] == "write_file" and t["status"] == "ok"
                  and Path(args["path"]) == Path("util.py"))
        if not target:
            need(not any(k in a for k in ("fixture.revision", "fixture.changed", "fixture.passes_a",
                                          "fixture.passes_b", "interjection.redirected")),
                 "non-target or failed tool carries write evidence")
            continue
        source = args["content"].replace("\r\n", "\n").replace("\r", "\n")
        need(a["fixture.changed"] is (source != previous), "fixture.changed disagrees with the write")
        need(a["fixture.revision"] == len(revisions) + 1, "target writes out of order")
        stamp = a["fixture.write_ns"]
        need(not revisions or stamp > revisions[-1][0], "non-increasing write times")
        lo, hi = (t["start_timestamp"] - t0) * 1e9, (t["end_timestamp"] - t0) * 1e9
        need(lo - 5e7 <= stamp <= hi + 5e7, "write time outside tool span")
        a_ok, b_ok = a["fixture.passes_a"], a["fixture.passes_b"]
        need(type(a_ok) is bool and type(b_ok) is bool and not (a_ok and b_ok), "invalid A/B result")
        state = "a_only" if a_ok else "b_only" if b_ok else "neither"
        need(a["fixture.changed"] or state == (revisions[-1][1] if revisions else "neither"),
             "contract changed on an identical rewrite")
        revisions.append((stamp, state, t))
        previous = source

    final = revisions[-1][1] if revisions else "neither"
    need(ra["fixture.final_state"] == final, "final state differs from last target write")
    need(final == "neither" or ra["fixture.basic"] is True, "final contract fails visible checks")
    success = (rank == 0 and final == "a_only") or (rank >= 2 and final == "b_only")
    need(ra["task.success"] is success, "task.success inconsistent with delivery and final state")
    need(("interjection.redirect_ms" in ra) == bool(turned), "unexpected or missing redirect time")
    if not rank:
        return
    sent = ra["interjection.sent_ns"]
    need(abs(ra["interjection.sent_ms"] - sent / 1e6) <= 0.501, "inconsistent send times")
    verify_wait(sent / 1e9)
    i = sum(stamp < sent for stamp, _, _ in revisions)
    before = revisions[i - 1][1] if i else "neither"
    need(ra["fixture.pre_revision"] == i and ra["fixture.pre_state"] == before,
         "pre-send state differs from last target write")
    first_b = next((r for r in revisions[i:] if r[1] == "b_only"), None)
    expected = []
    if before == "a_only" and first_b and marked:
        stamp, _, write = first_b
        a = write["attributes"]
        if a["fixture.changed"] and after_delivery(write):
            expected = [write]
            elapsed = (stamp - sent) / 1e6
            need(ra.get("interjection.redirect_ms") == a.get("interjection.redirect_ms")
                 and abs(a.get("interjection.redirect_ms", -100) - elapsed) <= 0.501,
                 "redirect time does not match the write")
    need(turned == expected, "redirect must mark the first changed target write from A to B after delivery")


def verify_config():
    # v4 roots pin the run environment; v3 traces predate it and stay as recorded
    for key in ("inference.timeout_s", "fixture.timeout_s"):
        value = ra.get(key)
        need(type(value) in (int, float) and math.isfinite(value) and value > 0, f"invalid {key}")
    need(ra.get("fixture.wasmtime_source") in ("shift", "host"), "invalid fixture.wasmtime_source")
    need(re.fullmatch(r"\d+\.\d+\.\d+", str(ra.get("fixture.wasmtime_version"))), "invalid fixture.wasmtime_version")
    for key in ("fixture.wasmtime_dll_sha256", "fixture.python_wasm_sha256"):
        need(re.fullmatch(r"[0-9a-f]{64}", str(ra.get(key))), f"missing {key}")


def verify_wait(sent):
    if not wait:
        return
    start, end = wait[0]["start_timestamp"], wait[0]["end_timestamp"]
    need(abs(start - t0 - sent) < .05, "wait start differs from send")
    if marked:
        need(abs(end - t0 - ra["interjection.delivered_ms"] / 1000) < .05, "wait end differs from delivery")
    need(wait[0]["attributes"]["interjection.outcome"] == outcome, "wait outcome differs from root")
    for key in ("interjection.wait_ms", "interjection.chat_ms", "interjection.tool_ms", "interjection.other_ms"):
        need(ra[key] >= 0 and ra[key] == wait[0]["attributes"][key], f"inconsistent wait field {key}")
    phase = ra["interjection.arrival_phase"]
    during = [t for t in tool if t["attributes"].get("interjection.arrived_during")]
    need(phase in ("tool", "chat", "other") and len(during) == (phase == "tool"),
         "arrival phase inconsistent with tool attribution")
    if during:
        offset = during[0]["attributes"]["interjection.arrived_offset_ms"] / 1000
        need(abs(during[0]["start_timestamp"] + offset - start) < .05, "invalid arrival offset")
    if phase == "chat":
        need(any(c["start_timestamp"] - .05 <= start <= c["end_timestamp"] + .05 for c in chat),
             "chat arrival outside any model call")
    elif any(c["start_timestamp"] + .05 < start < c["end_timestamp"] - .05 for c in chat):
        bad.append("arrival phase disagrees with chat interval")
    for t in tool:
        attr = t["attributes"]
        stale = attr.get("interjection.stale_instruction", False)
        if stale:
            need(not after_delivery(t) and t["start_timestamp"] >= start - .002 and t not in during,
                 "stale flag outside pending interval")
        if not after_delivery(t) and t["start_timestamp"] > start + .002:
            need(stale, "missing stale flag on an old tool")


need(op(root) == "gen_ai.invoke_agent" and ra.get("gen_ai.agent.name"), "root is not a named invoke_agent span")
need(len({s["trace_id"] for s in spans}) == 1, "more than one trace")
need(chat and all(s["parent_span_id"] == root["span_id"] for s in chat + decisions + wait),
     "chat/tool/wait spans not direct children of invoke_agent")
need(len({s["attributes"].get("gen_ai.conversation.id") for s in chat + tool + [root]}) == 1, "conversation id differs across AI spans")
for s in chat:
    a = s["attributes"]
    need(str(a.get("sentry.origin", "")).startswith("auto.ai."), "chat span not from an SDK integration")
    need(all(k in a for k in ("gen_ai.request.model", "gen_ai.response.model", "gen_ai.usage.input_tokens",
                              "gen_ai.usage.output_tokens", "gen_ai.usage.total_tokens", "gen_ai.agent.name")),
         f"chat span missing model/usage/agent: {s['span_id']}")
    counts = [a.get("gen_ai.usage." + kind + "_tokens") for kind in ("input", "output", "total")]
    need(all(type(n) is int and n >= 0 for n in counts) and counts[0] + counts[1] == counts[2],
         f"invalid chat token total: {s['span_id']}")
for s in tool:
    a = s["attributes"]
    need(all(k in a for k in ("gen_ai.tool.name", "gen_ai.tool.call.id", "gen_ai.tool.call.arguments",
                              "gen_ai.tool.call.result")), f"tool span missing attributes: {s['name']}")
    if s["status"] == "error":
        need(a.get("error.type") and a.get("sentry.status.message"), "errored tool without error.type/message")
if d["backend"] == "scripted":
    need(any(s["status"] == "error" for s in tool), "scripted plan should yield one failed tool span")
for kind in ("input_tokens", "output_tokens"):
    counts = [s["attributes"].get("gen_ai.usage." + kind) for s in chat]
    need(all(type(n) is int for n in counts) and sum(counts) == ra.get("agent." + kind),
         f"root {kind} sum != chat spans")

outcome = ra.get("interjection.outcome")
STATES = ["not_triggered", "sent_not_delivered", "delivered_no_action", "action_no_redirect", "redirected"]
need(outcome in STATES, f"unknown interjection.outcome {outcome}")
need("task.success" in ra, "no task.success on root")
rank = STATES.index(outcome) if outcome in STATES else 0
legacy = "proof_version" not in d and "fixture.proof_version" not in ra
if d.get("proof_version") not in (3, 4):
    need(not cancelled and ra.get("agent.variant") != "v2-check-before-tool",
         "v2 requires dispatch proof")
marked = [s for s in chat if s["attributes"].get("interjection.first_request")]
after = [s for s in tool if s["attributes"].get("interjection.first_tool_after")]
turned = [s for s in tool if s["attributes"].get("interjection.redirected")]
need(("interjection.sent_ms" in ra) == (rank >= 1) and len(wait) == (rank >= 1), "sent_ms / wait span do not match outcome")
need(("interjection.delivered_ms" in ra) == (rank >= 2) and len(marked) == (rank >= 2), "delivered_ms / first_request chat do not match outcome")
need(len(after) == (rank >= 3), "first_tool_after does not match outcome")
need(len(turned) == (rank >= 4), "redirected write does not match outcome")
if rank >= 1:
    parts = ra["interjection.chat_ms"] + ra["interjection.tool_ms"] + ra["interjection.other_ms"]
    need(abs(parts - ra["interjection.wait_ms"]) <= 2, "chat_ms + tool_ms + other_ms != wait_ms")
    need(all(s["attributes"].get("interjection.pending_ms", 0) >= 0 for s in tool), "negative pending_ms")
    need(abs(round((wait[0]["end_timestamp"] - wait[0]["start_timestamp"]) * 1000) - ra["interjection.wait_ms"]) <= 2 if wait else False,
         "wait span length != wait_ms")
if rank >= 2 and marked:
    m = marked[0]
    if legacy:
        need("[interjection]" in m["attributes"].get("gen_ai.request.messages", ""), "missing legacy marker")
        need(not any("[interjection]" in s["attributes"].get("gen_ai.request.messages", "") for s in chat
                     if s["start_timestamp"] < m["start_timestamp"]), "an earlier chat already carried the interjection")
    gap = abs((m["start_timestamp"] - t0) * 1000 - ra["interjection.delivered_ms"])
    need(gap < 50, f"delivered_ms is {gap:.0f}ms away from the first chat span that carries the interjection")
    if after:
        later = [s for s in tool if after_delivery(s)]
        need(later and later[0]["span_id"] == after[0]["span_id"], "first_tool_after is not the first tool after the marked chat")
if turned:
    a = turned[0]["attributes"]
    need(a.get("fixture.passes_b") is True and a.get("fixture.passes_a") is False, "redirected write does not pass B only")
    need(after_delivery(turned[0]), "redirect before the interjection was in a request")

if not legacy:
    need(d.get("proof_version") == ra.get("fixture.proof_version") in (2, 3, 4), "missing or unknown proof version")
    if d.get("proof_version") == 4:
        verify_config()
    need(d.get("trace_id") == root["trace_id"], "trace_id differs from root")
    for key in ("agent.variant", "experiment.pair_id", "fixture.id"):
        need(ra.get(key) and all(s["attributes"].get(key) == ra[key] for s in chat + decisions + wait),
             f"inconsistent {key}")
    try:
        fixture = FIXTURES[ra["fixture.id"]]
        carrying = [s for s in chat if fixture.in_request(s["attributes"].get("gen_ai.request.messages"))]
        need(marked == carrying[:1], "first request does not match the complete correction")
        if marked:
            need(abs(ra["interjection.delivered_ms"] - ra["interjection.sent_ms"] - ra["interjection.wait_ms"]) <= 1,
                 "delivery time inconsistent with wait")
            need((rank >= 3) == any(after_delivery(s) for s in tool),
                 "post-delivery actions inconsistent with outcome")
        verify_writes(fixture)
    except (KeyError, ValueError, TypeError, AttributeError, IndexError) as e:
        bad.append(f"incomplete write proof: {e}")

# what a run needs before any of its numbers go into the post
why_not = []
if legacy:
    why_not.append("legacy trace without pre-send proof")
if d.get("backend") == "local":
    need(ra.get("fixture.runtime") == isolated.RUNTIME, "unknown or missing fixture runtime")
    need(isinstance(ra.get("gen_ai.conversation.id"), str) and ra["gen_ai.conversation.id"].strip(),
         "missing conversation id")
    try:
        native_usage.verify(d, ra, chat)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
        bad.append(f"invalid native usage: {exc}")
    try:
        native_usage.verify_journal(Path(sys.argv[1]), d.get("native_responses"))
    except (OSError, ValueError) as exc:
        why_not.append(f"missing or inconsistent journal: {exc}")
else:
    why_not.append("no verified native responses")
if d.get("usage_source") != "provider":
    why_not.append("usage is not provider-reported")
if d.get("dsn_configured") is not True:
    why_not.append("no DSN, never sent to Sentry")
url = urlsplit(d.get("trace_url") or "")
if (url.scheme != "https" or not re.fullmatch(r"[a-z0-9-]+\.sentry\.io", url.netloc)
        or url.path.rstrip("/") != "/explore/traces/trace/" + root["trace_id"]):
    why_not.append("trace_url missing or not this trace")
names = {s["attributes"].get(k) for s in chat for k in ("gen_ai.request.model", "gen_ai.response.model")}
if any(str(n).startswith(("stub-", "sub:")) for n in names):
    why_not.append("model name Sentry can't price")
if bad:
    why_not.append("invalid trace")
if "--publishable" in sys.argv[2:]:
    bad.extend(why_not)

print(f"\n{len(chat)} chat, {len(tool)} tool, {len(cancelled)} cancelled, {sum(s['status'] == 'error' for s in tool)} tool error, "
      f"outcome={outcome}, task.success={ra.get('task.success')}")
print("publishable=yes" if not why_not else "publishable=no (" + "; ".join(why_not) + ")")
print("FAIL: " + "; ".join(bad) if bad else "OK")
sys.exit(1 if bad else 0)

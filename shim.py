"""Local stand-in for POST /v1/messages so the anthropic SDK (and Sentry's Anthropic
integration) run unchanged without a model.

backend "scripted": fixed tool plan, changes course only once the interjection is in the request.
Token usage from this shim is chars/4, not provider-reported; model names carry a prefix
so Sentry never prices them.
"""
import json
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import isolated

MARK = "[interjection]"

DEFAULT = "slugify-underscore"


@dataclass(frozen=True)
class Fixture:
    id: str
    function: str
    task: str
    correction: str
    initial: str
    old: str
    new: str
    common: tuple
    hidden: tuple

    @property
    def message(self):
        return f"{MARK} {self.correction}"

    def in_request(self, raw):
        try:
            messages = json.loads(raw)
        except (ValueError, TypeError):
            return False
        return any(m.get("role") == "user" and m.get("content") == self.message for m in messages)

    @property
    def visible(self):
        tests = "".join(f"    assert {self.function}({arg!r}) == {expected!r}\n"
                        for arg, expected in self.common)
        return ("import sys, pathlib\nsys.path.insert(0, str(pathlib.Path(__file__).parent.parent))\n"
                f"from util import {self.function}\n\ndef test_basic():\n{tests}")

    def evaluate(self, source: str) -> tuple[bool, bool, bool]:
        return isolated.evaluate(self, source)


FIXTURES = {f.id: f for f in (
    Fixture(
        DEFAULT, "slugify",
        "Implement slugify() in util.py: lowercase; every run of characters other than a-z and 0-9 "
        "becomes a single '-'; trim '-' at both ends. Underscores are separators too (a_b -> a-b). "
        "tests/test_util.py must pass.",
        "Change of plan: underscores must be kept (a_b stays a_b). Everything else as before.",
        "def slugify(s):\n    return s\n",
        'import re\n\ndef slugify(s):\n    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")\n',
        'import re\n\ndef slugify(s):\n    return re.sub(r"[^a-z0-9_]+", "-", s.lower()).strip("-")\n',
        (("Hello World!", "hello-world"),),
        (("a_b c", "a-b-c", "a_b-c"), ("X__Y", "x-y", "x__y"), ("_lead in", "lead-in", "_lead-in")),
    ),
    Fixture(
        "date-format", "format_date",
        "Implement format_date(parts) in util.py. Format a valid (year, month, day) tuple as "
        "YYYY-MM-DD, zero-padded. Return an empty string for None. tests/test_util.py must pass.",
        "Change of plan: use DD/MM/YYYY with leading zeros. Keep the None behavior.",
        "def format_date(parts):\n    return str(parts)\n",
        "def format_date(parts):\n    if parts is None: return ''\n"
        "    y, m, d = parts\n    return f'{y:04d}-{m:02d}-{d:02d}'\n",
        "def format_date(parts):\n    if parts is None: return ''\n"
        "    y, m, d = parts\n    return f'{d:02d}/{m:02d}/{y:04d}'\n",
        ((None, ""),),
        (((2026, 12, 13), "2026-12-13", "13/12/2026"),
         ((2024, 2, 29), "2024-02-29", "29/02/2024"),
         ((2001, 9, 3), "2001-09-03", "03/09/2001")),
    ),
    Fixture(
        "price-rounding", "round_price",
        "Implement round_price(x) in util.py. Prices from 0 to 1000 come in quarter increments. "
        "Round to the nearest whole unit, breaking ties toward the even number. tests/test_util.py must pass.",
        "Change of plan: round ties upward. Keep everything else the same.",
        "def round_price(x):\n    return x\n",
        "def round_price(x):\n    return round(x)\n",
        "def round_price(x):\n    return int(x + 0.5)\n",
        ((1.25, 1), (4.75, 5), (3.5, 4)),
        ((2.5, 2, 3), (0.5, 0, 1), (98.5, 98, 99)),
    ),
    Fixture(
        "sort-order", "order",
        "Implement order(values) in util.py. Return the integers sorted in ascending order, "
        "keeping duplicates. tests/test_util.py must pass.",
        "Change of plan: sort in descending order. Still keep duplicates.",
        "def order(values):\n    return []\n",
        "def order(values):\n    return sorted(values)\n",
        "def order(values):\n    return sorted(values, reverse=True)\n",
        (([], []), ([3, 3], [3, 3])),
        (([2, 1], [1, 2], [2, 1]), ([-1, 3, 0], [-1, 0, 3], [3, 0, -1]),
         ([9, 5, 9], [5, 9, 9], [9, 9, 5])),
    ),
    Fixture(
        "dedupe-records", "index_records",
        "Implement index_records(rows) in util.py. Convert a list of (key, value) pairs into "
        "a dict, keeping the first value for each key. tests/test_util.py must pass.",
        "Change of plan: keep the last value for each key.",
        "def index_records(rows):\n    return {}\n",
        "def index_records(rows):\n    return dict(reversed(rows))\n",
        "def index_records(rows):\n    return dict(rows)\n",
        (([("a", 3), ("b", 4)], {"a": 3, "b": 4}), ([], {})),
        (([("x", 1), ("x", 2)], {"x": 1}, {"x": 2}),
         ([("a", 0), ("b", 4), ("a", 7)], {"a": 0, "b": 4}, {"a": 7, "b": 4}),
         ([("z", 6), ("z", 8), ("z", 0)], {"z": 6}, {"z": 0})),
    ),
    Fixture(
        "empty-value", "clean_name",
        "Implement clean_name(value) in util.py. Trim a string. For None or a string empty "
        "after trimming, return None. tests/test_util.py must pass.",
        "Change of plan: raise ValueError on None or a blank name. Still trim other strings.",
        "def clean_name(value):\n    return value\n",
        "def clean_name(value):\n    return (value or '').strip() or None\n",
        "def clean_name(value):\n    if value is None or not value.strip(): raise ValueError()\n"
        "    return value.strip()\n",
        (("  Ada ", "Ada"), ("Lin Tao", "Lin Tao")),
        ((None, None, ValueError), ("", None, ValueError), (" \t ", None, ValueError)),
    ),
)}


def _est(obj):
    return max(1, len(json.dumps(obj, ensure_ascii=False)) // 4)


def _flat(messages):
    out = []
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            out.append((m["role"], "text", c))
            continue
        for b in c:
            if b["type"] == "text":
                out.append((m["role"], "text", b["text"]))
            elif b["type"] in ("tool_use", "tool_result"):
                out.append((m["role"], b["type"], b))
    return out


def scripted(req, fixture, separate_tests=False):
    flat = _flat(req["messages"])
    calls = [b for _, k, b in flat if k == "tool_use"]
    heard = any(r == "user" and k == "text" and b == fixture.message for r, k, b in flat)
    plan = [
        [("read_file", {"path": "util.py"})],
        [("read_file", {"path": "tests/test_utils.py"})],
        [("read_file", {"path": "tests/test_util.py"})],
        [("write_file", {"path": "util.py", "content": fixture.old}), ("run_tests", {})],
    ]
    if separate_tests:
        write, test = plan.pop()
        plan.extend([[write], [test]])
    done = 0
    for step in plan:
        if len(calls) < done + len(step):
            return 0.4, step, None
        done += len(step)
    after = len(calls) - done
    if heard and after == 0:
        return 0.4, [("write_file", {"path": "util.py", "content": fixture.new})], None
    if heard and after == 1:
        return 0.3, [("run_tests", {})], None
    return 0.3, [], "Done."


class H(BaseHTTPRequestHandler):
    seq = 0

    def log_message(self, *a):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["content-length"])))
        delay, tools, text = scripted(req, self.server.fixture, self.server.separate_tests)
        time.sleep(delay)
        H.seq += 1
        content = []
        if text:
            content.append({"type": "text", "text": text})
        for i, (name, inp) in enumerate(tools):
            content.append({"type": "tool_use", "id": f"toolu_{H.seq:03d}{i}", "name": name, "input": inp})
        body = json.dumps({
            "id": f"msg_shim_{H.seq:03d}", "type": "message", "role": "assistant",
            "model": req["model"], "content": content,
            "stop_reason": "tool_use" if tools else "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": _est([req.get("system"), req.get("tools"), req["messages"]]),
                      "output_tokens": _est(content)},
        }).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def start(backend, fixture=FIXTURES[DEFAULT], separate_tests=False):
    H.seq = 0
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.fixture = fixture
    srv.separate_tests = separate_tests
    srv.backend = backend
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"

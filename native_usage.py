"""Loopback-only llama-server client and offline audit of /v1/messages responses."""
import hashlib
import json
import os
import re

PROVIDER = "llama.cpp"
JOURNAL = ".responses.jsonl"
# one CPU call reached 825 s in the 12-16 preflight, too close to the old 900
MODEL_TIMEOUT_S = float(os.environ.get("MODEL_TIMEOUT_S", 1800))


def journal_path(path):
    return path.with_name(path.name + JOURNAL)


def verify_journal(path, responses):
    raw = journal_path(path).read_bytes()
    records = [json.loads(line.decode("utf-8")) for line in raw.splitlines()]
    if not records or not all(isinstance(body, str) for body in records) or records != responses:
        raise ValueError("journal differs from native responses")
    return hashlib.sha256(raw).hexdigest()


def endpoint(url):
    match = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})", url or "")
    if not match or int(match[1]) > 65535:
        raise ValueError("expected http://127.0.0.1:<port> without a path")
    return url


def digest(raw):
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def parse(raw, model):
    msg = json.loads(raw)
    if (msg["type"] != "message" or msg["role"] != "assistant" or msg["model"] != model
            or not isinstance(msg["id"], str) or not msg["id"] or msg["id"].startswith("msg_shim_")
            or not isinstance(msg["content"], list)):
        raise ValueError("unexpected model or response identity")
    u = msg["usage"]
    read, write = u.get("cache_read_input_tokens", 0), u.get("cache_creation_input_tokens", 0)
    if any(type(n) is not int or n < 0 for n in (u["input_tokens"], u["output_tokens"], read, write)):
        raise ValueError("invalid native token counts")
    total_in = u["input_tokens"] + read + write
    if not total_in:
        raise ValueError("no input tokens for a nonempty request")
    return msg, total_in, u["output_tokens"], read, write


def local_client(url, model, responses, journal):
    # Keep the offline validator independent of the SDK and its transport.
    import anthropic
    import httpx2

    endpoint(url)
    if os.environ.get("ANTHROPIC_CUSTOM_HEADERS"):
        raise ValueError("unset ANTHROPIC_CUSTOM_HEADERS before local inference")

    def guard(req):
        if req.method != "POST" or req.url != httpx2.URL(url + "/v1/messages"):
            raise ValueError("unexpected local request")

    def record(response):
        if response.status_code != 200:
            raise ValueError(f"local inference failed with HTTP {response.status_code}")
        raw = response.read().decode("utf-8")
        # Keep partial runs if a later request fails, without saving request headers.
        journal.write(json.dumps(raw, ensure_ascii=False) + "\n")
        journal.flush()
        parse(raw, model)
        responses.append(raw)

    http = httpx2.Client(trust_env=False, follow_redirects=False,
                         event_hooks={"request": [guard], "response": [record]})
    return anthropic.Anthropic(api_key="local", webhook_key="local", base_url=url, http_client=http,
                               max_retries=0, timeout=MODEL_TIMEOUT_S)


def verify(data, root, chats):
    endpoint(data["endpoint"])
    raw = data["native_responses"]
    model = data["model"]
    if (not isinstance(raw, list) or not raw or len(raw) != len(chats)
            or len(raw) != root["agent.turns"] or data["usage_source"] != "provider"
            or data.get("proof_version") not in (3, 4) or not isinstance(model, str) or not model.strip()
            or root["gen_ai.request.model"] != model or root["gen_ai.provider.name"] != PROVIDER):
        raise ValueError("incomplete native inference record")
    seen = set()
    inputs = outputs = 0
    for turn, (body, span) in enumerate(zip(raw, chats), 1):
        msg, n_in, n_out, read, write = parse(body, model)
        a = span["attributes"]
        calls = [b for b in msg["content"] if b["type"] == "tool_use"]
        if (msg["id"] in seen or span["status"] != "ok" or a["inference.response_sha256"] != digest(body)
                or a["gen_ai.provider.name"] != PROVIDER or a["gen_ai.request.model"] != model
                or a["gen_ai.response.model"] != model or a["gen_ai.response.id"] != msg["id"]
                or a["gen_ai.response.finish_reasons"] != [msg["stop_reason"]]
                or calls != json.loads(a.get("gen_ai.response.tool_calls", "[]"))):
            raise ValueError(f"native response differs from chat {turn}")
        seen.add(msg["id"])
        expected = {"input_tokens": n_in, "output_tokens": n_out, "total_tokens": n_in + n_out,
                    "cache_read.input_tokens": read, "cache_creation.input_tokens": write}
        for key, value in expected.items():
            observed = a["gen_ai.usage." + key]
            if type(observed) is not int or observed != value:
                raise ValueError(f"native {key} differs from chat {turn}")
        inputs += n_in
        outputs += n_out
    for key, value in (("agent.input_tokens", inputs), ("agent.output_tokens", outputs)):
        if type(root[key]) is not int or root[key] != value:
            raise ValueError(f"native {key} differs from root")

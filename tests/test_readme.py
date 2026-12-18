import io
import json
import shlex
import sys
import urllib.request
from pathlib import Path

import pairs
import runner

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8").replace("\\\n", " ")


def code(title):
    text = README.split(f"\n## {title}\n", 1)[1].split("\n## ", 1)[0]
    return [line.strip() for block in text.split("```")[1::2] for line in block.splitlines()[1:] if line.strip()]


def servers(title):
    return [" ".join(line.split()) for line in code(title) if line.startswith("llama-server ")]


def test_both_sections_start_the_server():
    assert servers("Run it")
    assert servers("The formal batch")


def test_readme_server_commands_pass_the_runner_check(monkeypatch):
    # runner.py compares the live llama-server command line to the plan, so the README has to spell both the same way
    plan_cmd = shlex.split(next(line for line in code("The formal batch") if "pairs.py plan" in line).rstrip("&").strip())
    opt = lambda name: plan_cmd[plan_cmd.index(name) + 1]
    plan = {"python": sys.version.split()[0], "root": {}, "code_sha256": "", "model": opt("--model"), "manifest_sha256": "",
            "manifest": {"server_dir": opt("--server-dir"), "server_args": pairs.server_args(opt("--model"), opt("--model-file"))}}
    monkeypatch.setattr(pairs, "pinned_root", lambda: {})
    monkeypatch.setattr(pairs, "code_digest", lambda: "")
    monkeypatch.setattr(pairs, "manifest", lambda *a: {})
    monkeypatch.setattr(pairs, "digest", lambda data: "")
    # whatever is listening on 8080 here must not decide the result
    reply = json.dumps({"data": [{"id": plan["model"]}]}).encode()
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(reply))
    for server in servers("Run it") + servers("The formal batch"):
        monkeypatch.setattr(runner, "server_command_line", lambda: [server])
        assert runner.preflight(plan) == [], server


def test_formal_batch_never_starts_on_a_stale_plan_or_hash():
    # a looser check let six broken variants through in review, including a commented-out && and a plan in another folder
    lines = code("The formal batch")
    chain = lines[next(i for i, line in enumerate(lines) if "pairs.py plan" in line):]
    assert len(chain) == 5, chain
    plan = shlex.split(chain[0], comments=True)
    assert plan[:6] == ["python", "-X", "utf8", "pairs.py", "plan", "plans/formal"], chain[0]
    assert plan[-1] == "&&" and plan.count("&&") == 1, chain[0]
    assert not {"||", ";", "&", "|"} & set(plan) and "#" not in chain[0], chain[0]
    assert chain[1:] == [
        "SHA=$(sha256sum plans/formal/plan.json) &&",
        "SHA=${SHA%% *} &&",
        'bash run_formal.sh plans/formal "$SHA" 6 &&',
        'MIN_HEADROOM_MB=6144 bash run_formal.sh plans/formal "$SHA" 12',
    ]

import shlex
from pathlib import Path

import pairs
import runner

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8").replace("\\\n", " ")


def test_readme_server_commands_pass_the_runner_check(monkeypatch):
    # runner.py compares the live llama-server command line to the plan, so the README has to spell both the same way
    plan_cmd = shlex.split(next(line for line in README.splitlines() if "pairs.py plan" in line))
    opt = lambda name: plan_cmd[plan_cmd.index(name) + 1]
    plan = {"python": "0", "root": {}, "code_sha256": "", "model": opt("--model"), "manifest_sha256": "",
            "manifest": {"server_dir": opt("--server-dir"), "server_args": pairs.server_args(opt("--model"), opt("--model-file"))}}
    monkeypatch.setattr(pairs, "manifest", lambda *a: {})
    servers = [" ".join(line.split()) for line in README.splitlines() if line.lstrip().startswith("llama-server ")]
    assert servers
    for server in servers:
        monkeypatch.setattr(runner, "server_command_line", lambda: [server])
        assert not [p for p in runner.preflight(plan) if "llama-server" in p], server

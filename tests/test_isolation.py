import os
from pathlib import Path
import shutil
import sys
from unittest.mock import Mock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agent
from shim import DEFAULT, FIXTURES

F = FIXTURES[DEFAULT]


@pytest.fixture
def repo():
    path = agent.make_repo(F)
    try:
        yield path
    finally:
        if path.exists():
            shutil.rmtree(path)


def visible(repo, source):
    (repo / "util.py").write_text(source, encoding="utf-8")
    span = Mock()
    result = agent.run_tool(repo, "run_tests", {}, 0, span, agent.Interjection(F), 0)
    return dict(call.args for call in span.set_attribute.call_args_list), result


@pytest.mark.parametrize("check", [
    "assert not any(k in os.environ for k in ('HARNESS_SENTINEL', 'SENTRY_DSN', 'SENTRY_ORG', 'HOME', 'USERPROFILE'))",
    "assert sys.platform == 'wasi' and os.getcwd() == '/' and not any(':' in p for p in sys.path)",
    "assert not os.path.exists(CANARY) and not os.path.exists(MAIN)",
    "try:\n    with open('util.py', 'a'): pass\nexcept OSError: pass\nelse: raise AssertionError",
])
def test_both_paths_are_confined(repo, tmp_path, monkeypatch, check):
    marker = tmp_path / "harmless.txt"
    marker.write_text("outside")
    main = Path("README.md").resolve()
    assert marker.is_file() and main.is_file()
    monkeypatch.setenv("HARNESS_SENTINEL", "dummy-marker")
    source = (f"import sys, os\nCANARY = {str(marker)!r}\nMAIN = {str(main)!r}\n"
              + check + "\n" + F.old)
    hidden = F.evaluate(source)
    attrs, _ = visible(repo, source)
    assert (hidden, attrs["test.outcome"]) == ((True, False, True), "passed")


def test_generated_files_cannot_replace_visible_suite(repo):
    (repo / "tests" / "test_util.py").write_text("def test_nothing(): pass\n")
    (repo / "conftest.py").write_text("raise RuntimeError('not a trusted plugin')\n")
    attrs, result = visible(repo, F.initial)
    assert attrs["test.exit_code"] == 1 and "test_basic" in result
    attrs, _ = visible(repo, F.new)
    assert attrs["test.outcome"] == "passed"


def test_tool_rejects_untrusted_paths_before_resolution(repo):
    for name in ("../AGENTS.md", "util.py:ads", "util.py.", "tests/test_util.py", "conftest.py", "NUL", "D:/tmp/file"):
        with pytest.raises(ValueError):
            agent.run_tool(repo, "write_file", {"path": name, "content": ""}, 0, Mock(), agent.Interjection(F), 0)


def test_failed_client_cleans_fixture(repo):
    client = Mock()
    client.messages.create.side_effect = RuntimeError("endpoint down")
    with patch.object(agent, "make_repo", return_value=repo), \
            patch.object(agent.sentry_sdk, "ai", create=True), patch.object(agent.sentry_sdk, "start_span"), \
            pytest.raises(RuntimeError, match="endpoint down"):
        agent.run(client, "local", 0, "chat", 0, F)
    assert not repo.exists()


def test_json_array_does_not_turn_a_tuple_into_a_passing_list():
    f = FIXTURES["sort-order"]
    source = "def order(values): return tuple(sorted(values, reverse=True))"
    assert f.evaluate(source) == (False, False, False)
    assert agent.shim.isolated.visible(f, source)[0] == 1


def test_early_exit_cannot_report_a_passing_suite():
    source = "import sys\nprint('1 passed')\nsys.exit(0)"
    assert F.evaluate(source) == (False, False, False)
    with pytest.raises(agent.shim.isolated.WorkerError, match="incomplete pytest run"):
        agent.shim.isolated.visible(F, source)


def test_worker_timeout_has_no_in_process_fallback(monkeypatch):
    import subprocess
    def stopped(cmd, **kwargs):
        assert "-I" in cmd and "-S" in cmd
        assert set(kwargs["env"]) <= {"SystemRoot", "PROCESSOR_ARCHITECTURE"}
        assert Path(kwargs["cwd"]).is_dir() and kwargs["timeout"] > 0
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
    monkeypatch.setattr(subprocess, "run", stopped)
    for operation in (F.evaluate, lambda source: agent.shim.isolated.visible(F, source)):
        with pytest.raises(agent.shim.isolated.WorkerError, match="timeout"):
            operation(F.old)


def test_pinned_runtime_reaches_the_worker_and_never_falls_back(monkeypatch):
    import subprocess
    isolated = agent.shim.isolated
    seen = []

    def spawn(cmd, **kwargs):
        seen.append(cmd)
        assert "faulthandler" in cmd
        raise OSError("spawn refused")

    monkeypatch.setattr(subprocess, "run", spawn)
    monkeypatch.setenv("FIXTURE_WASMTIME", "host")
    with pytest.raises(isolated.WorkerError, match="launch failed: OSError"):
        F.evaluate(F.old)
    # the expected DLL hash travels after the runtime directory
    runtime = str(isolated.HOST_RUNTIME)
    assert seen[0][-2:] == [runtime, isolated.EXPECTED_DLL.get(runtime, "")]
    monkeypatch.setenv("FIXTURE_WASMTIME", "shift")
    assert isolated.wasmtime_dir() == (isolated.BASE / "runtime", "shift")
    monkeypatch.setenv("FIXTURE_WASMTIME", "elsewhere")
    with pytest.raises(isolated.WorkerError, match="FIXTURE_WASMTIME"):
        isolated.wasmtime_dir()

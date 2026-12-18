"""Run fixture code in a fresh, read-only WASI instance, never in the tracer."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

RUNTIME = "wasi-python3.13.17-pytest8.4.2-v1"
# filled by get_wasi.py; the worker gets a scrubbed environment, so this cannot come from an env var
BASE = Path(__file__).resolve().parent / "wasi"
HOST_RUNTIME = BASE / "runtime"
DLL = "wasmtime/win32-x86_64/_wasmtime.dll"
# filled by provenance(), so every worker loads the same DLL the root span names
EXPECTED_DLL = {}


class WorkerError(RuntimeError):
    pass


def timeout_s():
    return float(os.environ.get("FIXTURE_TIMEOUT_S", 30))


def wasmtime_dir():
    pinned = os.environ.get("FIXTURE_WASMTIME")
    runtime = BASE / "runtime"
    if pinned == "host":
        return HOST_RUNTIME, "host"
    if pinned == "shift":
        return runtime, "shift"
    if pinned:
        raise WorkerError(f"unknown FIXTURE_WASMTIME {pinned!r}")
    if os.access(runtime / "wasmtime", os.R_OK) and os.path.isfile(runtime / "wasmtime/__init__.py"):
        return runtime, "shift"
    return HOST_RUNTIME, "host"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def provenance():
    """Root span attributes, so a trace says which runtime judged it and how long it was allowed."""
    folder, source = wasmtime_dir()
    dist = [p.name for p in folder.glob("wasmtime-*.dist-info")]
    return {"fixture.timeout_s": timeout_s(), "fixture.wasmtime_source": source,
            "fixture.wasmtime_version": dist[0][len("wasmtime-"):-len(".dist-info")] if len(dist) == 1 else "unknown",
            "fixture.wasmtime_dll_sha256": EXPECTED_DLL.setdefault(str(folder), sha256(folder / DLL)),
            "fixture.python_wasm_sha256": sha256(BASE / "python/python.wasm")}


def commit_headroom_mb():
    # the 12-16 preflight hit Windows commit exhaustion; a failing worker should say how close it was
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (k, ctypes.c_ulonglong) for k in ("phys", "avail_phys", "page", "avail_page", "virt", "avail_virt", "avail_ext")]
    status = Status(length=ctypes.sizeof(Status))
    if not hasattr(ctypes, "windll") or not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return round(status.avail_page / 2**20)


def _run(source, program, tests=None):
    stage = "setup"
    started = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="fixture-guest-") as folder:
            root = Path(folder)
            (root / "util.py").write_text(source, encoding="utf-8")
            check = "import sys\nif sys.platform != 'wasi' or sys.version_info[:3] != (3, 13, 17): raise RuntimeError('unexpected runtime')\n"
            (root / "judge.py").write_text(check + program, encoding="utf-8")
            if tests is not None:
                (root / "tests").mkdir()
                (root / "tests/test_util.py").write_text(tests, encoding="utf-8")
            stage = "launch"
            runtime = wasmtime_dir()[0]
            # the runtime is chosen here, in the harness, so the worker cannot fall back to another copy
            result = subprocess.run(
                [sys.executable, "-X", "utf8", "-X", "faulthandler", "-I", "-S", str(Path(__file__).resolve()),
                 str(runtime), EXPECTED_DLL.get(str(runtime), "")],
                cwd=root, env={k: os.environ[k] for k in ("SystemRoot", "PROCESSOR_ARCHITECTURE") if k in os.environ},
                capture_output=True, timeout=timeout_s(), encoding="utf-8", errors="replace")
            stage = "cleanup"
    except subprocess.TimeoutExpired as exc:
        raise WorkerError("WASI fixture timeout") from exc
    except OSError as exc:
        # infrastructure, not a tool result the model should see
        raise WorkerError(f"WASI worker {stage} failed: {exc!r}") from exc
    if result.returncode:
        raise WorkerError(
            f"WASI worker failed (exit {result.returncode:#x}, {time.perf_counter() - started:.1f}s, "
            f"stdout {len(result.stdout)} chars, stderr {len(result.stderr)} chars, "
            f"commit headroom {commit_headroom_mb()} MiB): " + result.stderr[-600:])
    try:
        return json.loads(result.stdout)
    except ValueError as exc:
        raise WorkerError("no complete WASI result") from exc


_PROBE = """
import json
import sys
from contextlib import redirect_stdout
from io import StringIO

def call(fn, arg):
    try:
        value = fn(arg)
    except ValueError:
        return ["value_error"]
    except BaseException:
        return ["failed"]
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return ["failed"]
    return ["ok", type(value).__name__, value]

with redirect_stdout(StringIO()):
    try:
        import util
        fn = getattr(util, function)
    except BaseException:
        results = [["failed"]] * len(arguments)
    else:
        results = [call(fn, arg) for arg in arguments]
print(json.dumps(results, allow_nan=False))
"""


def evaluate(fixture, source):
    # Only the inputs cross into the guest. Keep expected answers in the harness.
    cases = fixture.common + fixture.hidden
    args = [case[0] for case in cases]
    results = _run(source, f"function = {fixture.function!r}\narguments = {args!r}\n" + _PROBE)
    if not isinstance(results, list) or len(results) != len(cases):
        raise WorkerError("invalid hidden result count")

    def matches(i, column):
        expected = cases[i][column]
        if expected is ValueError:
            return results[i] == ["value_error"]
        return results[i] == ["ok", type(expected).__name__, expected]

    common = len(fixture.common)
    basic = all(matches(i, 1) for i in range(common))
    hidden = range(common, len(cases))
    return basic and all(matches(i, 1) for i in hidden), basic and all(matches(i, 2) for i in hidden), basic


_PYTEST = """
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import pytest
if pytest.__version__ != "8.4.2":
    raise RuntimeError("unexpected pytest version")

class Report:
    passed = []
    def pytest_runtest_logreport(self, report):
        if report.when == "call" and report.passed:
            self.passed.append(report.nodeid)

report = Report()
buf = io.StringIO()
with redirect_stdout(buf), redirect_stderr(buf):
    code = pytest.main(["-s", "-q", "--rootdir=/", "--noconftest", "--assert=plain", "-p", "no:logging",
                        "-p", "no:faulthandler", "-p", "no:cacheprovider", "tests/test_util.py"],
                       plugins=[report])
print(json.dumps([int(code), report.passed, buf.getvalue()[-2000:]]))
"""


def visible(fixture, source):
    code, passed, output = _run(source, _PYTEST, fixture.visible)
    if code not in (0, 1, 2) or (code == 0 and passed != ["tests/test_util.py::test_basic"]):
        raise WorkerError("incomplete pytest run: " + output[-300:])
    return code, output


def _worker(runtime, expected):
    if expected and sha256(Path(runtime) / DLL) != expected:
        raise WorkerError("wasmtime DLL changed since the run started")
    sys.path.insert(0, runtime)
    import wasmtime as wasm

    config = wasm.Config()
    config.cache = str(BASE / "cache.toml")
    engine = wasm.Engine(config)
    module = wasm.Module.from_file(engine, str(BASE / "python/python.wasm"))
    linker = wasm.Linker(engine)
    linker.define_wasi()
    wasi = wasm.WasiConfig()
    wasi.argv = ["python", "-B", "-X", "utf8", "/judge.py"]
    wasi.env = [("PYTHONHOME", "/usr/local"), ("PYTHONPATH", "/pkg"), ("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")]
    for folder, guest in ((BASE / "python/lib", "/usr/local/lib"), (BASE / "libs", "/pkg"), (Path.cwd(), "/")):
        wasi.preopen_dir(str(folder), guest, fs_mutable=False)
    stream = bytearray()

    def collect(chunk):
        stream.extend(chunk[:max(0, 65537 - len(stream))])

    wasi.stdout_custom = collect
    errors = bytearray()
    wasi.stderr_custom = lambda chunk: errors.extend(chunk[:max(0, 2048 - len(errors))])
    with wasm.Store(engine) as store:
        store.set_limits(memory_size=192 * 1024 * 1024)
        store.set_wasi(wasi)
        try:
            linker.instantiate(store, module).exports(store)["_start"](store)
        finally:
            sys.stderr.buffer.write(errors)
    if len(stream) > 65536:
        raise WorkerError("oversize WASI result")
    sys.stdout.buffer.write(stream)


if __name__ == "__main__":
    # a worker spawned by an older harness passes no hash
    _worker(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")

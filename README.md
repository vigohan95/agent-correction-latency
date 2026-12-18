# agent-correction-latency

I change my mind halfway through an agent run. How long until the agent includes it in a request, and how long until the code changes?

This is the small coding agent I used to find out, traced with Sentry Agent Tracing. It's a Python loop on the Anthropic SDK, pointed at Qwen3.5-9B served by llama.cpp's `/v1/messages` endpoint on my CPU. It edits one file in a tiny fixture repo, runs pytest in a WASI sandbox, and a harness sends a correction ("Change of plan: sort in descending order") partway through.

Two versions of the loop:

- `v1-drain-between-turns` picks up a waiting correction only when it builds the next model request.
- `v2-check-before-tool` also checks before each tool call. If a correction is waiting, the pending call gets a `cancelled` result instead of running. A tool already cleared to run still finishes.

I ran 12 matched pairs (6 fixtures x 2 trigger points). In the 5 pairs where v2 cancelled a stale test, it got the correction into a request sooner in 3 and wrote the right code sooner in 2. In the six v1 runs where the correction went out during a model call, 75% of the wait was that call, and checking before tools can't touch it.

## What's here

```
agent.py          the agent loop, Sentry setup, hand-written invoke_agent / execute_tool / interjection spans
shim.py           the six fixtures, plus a scripted /v1/messages stand-in so you can run without a model
native_usage.py   llama.cpp client: loopback only, keeps every raw response so token counts can be checked later
isolated.py       runs model-written code in a fresh read-only WASI instance, never in the tracer process
check_trace.py    offline checks on an exported run (span tree, token sums, correction timing)
pairs.py          writes and audits a frozen 12-pair plan; runner.py runs it and keeps a receipt per attempt
run_formal.sh     the driver I used: one pair at a time, waits for an idle machine, stops at the first bad pair
get_wasi.py       fetches the WASI runtime (below)
results/          runs-24.csv and runs-24.md, plus the local export and raw llama.cpp responses for all 24 runs
```

`results/runs-24.csv` has one row per run, 25 columns, full trace IDs and Sentry's cost estimate. Each JSON file in `results/traces/` contains the spans I captured in the SDK's `before_send_span` hook, along with local run metadata and the model's raw replies. I checked the span IDs, operations, parent links and token counts against Sentry. The matching `.responses.jsonl` holds llama.cpp's raw replies one per line.

The quickest check needs no model, no DSN and no third-party packages:

```sh
python -X utf8 check_trace.py results/traces/pair-20261218-02-v1.json --publishable
```

It should print `publishable=yes` and `OK`.

## Setup

Windows x64, Python 3.11, and Git Bash for the shell snippets. The model server runs in its own terminal. I ran the batch on Python 3.11.9. The package versions (sentry-sdk 3.1.0, anthropic 2.20.0, httpx2 2.13.1) are pinned in `requirements.txt`.

```sh
python -m pip install -r requirements.txt
python get_wasi.py
```

`get_wasi.py` puts the sandbox in `./wasi`:

- `python/` is the WASI build of CPython 3.13.17 from [brettcannon/cpython-wasi-build](https://github.com/brettcannon/cpython-wasi-build/releases/tag/v3.13.17) (`python-3.13.17-wasi_sdk-24.zip`)
- `runtime/` is the `wasmtime==51.0.0` win_amd64 wheel from PyPI, unpacked rather than installed
- `libs/` is pytest 8.4.2 and its pure-Python deps, loaded inside the guest

The two archives are checked against sha256; the pytest packages are pinned by version. I ran it into a clean folder and the three trees hash to the same values the formal plan pinned, so this is the sandbox the 24 runs were judged in. `isolated.py` hard-codes the Windows Wasmtime DLL path and hands the worker only `SystemRoot` and `PROCESSOR_ARCHITECTURE`; on Linux or macOS you'd swap the wheel and the `DLL` constant.

## Run it

No model, no DSN. The scripted backend plays a fixed tool plan and only changes course once the correction is in the request:

```sh
SENTRY_DSN= SENTRY_ORG= python agent.py --backend scripted --out out/demo.json
python check_trace.py out/demo.json
```

With a model. I used the Q4_K_M file from [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) (sha256 `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`) and llama.cpp build 13004:

```sh
llama-server -m C:/models/Qwen3.5-9B-Q4_K_M.gguf --alias Qwen3.5-9B --host 127.0.0.1 --port 8080 -c 16384 -np 1 -t 8 --jinja
SENTRY_DSN=... SENTRY_ORG=your-org-slug \
  python agent.py --backend local --endpoint http://127.0.0.1:8080 --model Qwen3.5-9B \
  --fixture sort-order --variant v2 --trigger chat --trigger-delay 0.05 --slow 0 --out out/run1.json
```

Without `SENTRY_DSN` the spans still land in the `--out` file.

## The formal batch

Terminal one. Use the same absolute model path in both terminals, with forward slashes and no spaces. `runner.py` checks the command-line arguments literally, so a filename alone won't match a full path. Make sure the `llama-server` on your PATH comes from the folder you pass to `--server-dir`.

```sh
llama-server -m C:/models/Qwen3.5-9B-Q4_K_M.gguf --alias Qwen3.5-9B --host 127.0.0.1 --port 8080 -c 16384 -np 1 -t 8 --jinja
```

Terminal two, from the repo root, with your real Sentry values:

```sh
export SENTRY_DSN=... SENTRY_ORG=your-org-slug
python -X utf8 pairs.py plan plans/formal --model Qwen3.5-9B --seed 20261218 --server-dir C:/llama.cpp --model-file C:/models/Qwen3.5-9B-Q4_K_M.gguf &&
SHA=$(sha256sum plans/formal/plan.json) &&
SHA=${SHA%% *} &&
bash run_formal.sh plans/formal "$SHA" 6 &&
MIN_HEADROOM_MB=6144 bash run_formal.sh plans/formal "$SHA" 12
```

- `pairs.py plan` prints the `llama-server` arguments it pinned. If they don't match terminal one, restart the server with the printed line.
- `--server-dir` is the folder that holds `llama-server.exe` and its DLLs. `plans/formal` must not exist yet. The `&&` chain stops there if it does, so an old plan never starts.
- `--seed 20261218` is the seed my batch used. The default seed gives a different task and trigger order.
- `runner.py` refuses to start unless both `SENTRY_DSN` and `SENTRY_ORG` are set. Export them; a one-off `VAR=... command` prefix doesn't carry over to the next command.
- `run_formal.sh` takes the plan folder, the sha256 of its `plan.json`, and the pair count to stop at. It checks the plan hash once at startup.
- Before each pair it waits for CPU under 25% and enough free commit memory. I ran the first six pairs with the default 8 GiB floor and the last six with 6 GiB.

Tests: `python -m pytest -q tests`. Some of them start the WASI sandbox, so run `get_wasi.py` first.

## Changes from the copy that ran

I moved the harness and WASI runtime into this repo, changed how the runner gets its Sentry settings, and removed an unused experimental backend. I also adjusted the launcher and tests for the new layout. The published traces came from the original checkout, so a new plan here will have a different code hash.

MIT licensed.

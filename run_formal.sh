#!/bin/bash
# Run a frozen pairs.py plan one pair at a time and stop at the first pair the audit does not accept.
#   run_formal.sh <plan-dir> <plan-sha256> <stop-after-pairs>
# Waits for the machine to be quiet before each pair (commit headroom and CPU), never retries.
set -u
cd "$(dirname "$0")"
DIR=$1; SHA=$2; STOP_AFTER=$3
PY=${PY:-python}
HERE=.
MIN_HEADROOM_MB=${MIN_HEADROOM_MB:-8192}
MAX_CPU=${MAX_CPU:-25}
MAX_WAIT_S=${MAX_WAIT_S:-14400}
LOG=$DIR/driver.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
stop() { say "STOP: $*"; echo "$(date -u +%FT%TZ) $*" > "$DIR/STOPPED.txt"; exit 1; }

[ "$(sha256sum "$DIR/plan.json" | cut -d' ' -f1)" = "$SHA" ] || stop "plan.json differs from the reviewed sha256"

quiet() {
  local cpu head
  cpu=$(powershell -NoProfile -c "[math]::Round(((Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 5 -MaxSamples 12).CounterSamples.CookedValue | Measure-Object -Average).Average)")
  head=$($PY -c "import sys; sys.path.insert(0, '$HERE'); import isolated; print(isolated.commit_headroom_mb())")
  say "gate cpu60s=${cpu}% headroom=${head}MiB (need <${MAX_CPU}% and >=${MIN_HEADROOM_MB})"
  [ "${cpu%.*}" -lt "$MAX_CPU" ] && [ "$head" -ge "$MIN_HEADROOM_MB" ]
}

audit_ok() {
  # rows that ran must be clean; rows not yet run may only be missing with zero attempts; nothing else may appear
  $PY -X utf8 $HERE/pairs.py audit "$DIR" > "$DIR/audit-latest.json" 2>&1
  $PY -X utf8 - "$DIR/audit-latest.json" <<'EOF'
import json, sys
rows = json.load(open(sys.argv[1], encoding="utf-8"))
ran = [r for r in rows if r.get("attempts")]
bad = [r for r in rows if not (r["errors"] == [] and r.get("attempts") == 1)
       and not (r["errors"] == ["missing"] and r.get("attempts") == 0 and "pair" in r)]
pairs = {r["pair"] for r in ran}
if bad or any(sum(x.get("pair") == p for x in ran) != 2 for p in pairs):
    print("audit rejected:", [(r["file"], r["errors"], r.get("attempts")) for r in bad])
    sys.exit(1)
print(f"audit ok: {len(pairs)} pairs clean")
print(len(pairs), file=open(sys.argv[1] + ".pairs", "w"))
EOF
}

audit_ok >> "$LOG" 2>&1 || stop "audit before start"
done_pairs=$(cat "$DIR/audit-latest.json.pairs")
while [ "$done_pairs" -lt "$STOP_AFTER" ]; do
  waited=0
  until quiet; do
    [ $waited -ge $MAX_WAIT_S ] && stop "machine not quiet for ${MAX_WAIT_S}s"
    sleep 300; waited=$((waited + 360))
  done
  say "start pair $((done_pairs + 1))"
  $PY -X utf8 -u $HERE/runner.py "$DIR" --pairs 1 >> "$DIR/runner.log" 2>> "$DIR/runner.err" || stop "runner exit $? on pair $((done_pairs + 1))"
  audit_ok >> "$LOG" 2>&1 || stop "audit after pair $((done_pairs + 1))"
  done_pairs=$(cat "$DIR/audit-latest.json.pairs")
  say "pair $done_pairs accepted"
done
say "CHECKPOINT: $done_pairs pairs accepted, stopping as asked"

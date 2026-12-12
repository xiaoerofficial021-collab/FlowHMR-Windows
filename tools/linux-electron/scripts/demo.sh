#!/usr/bin/env bash
# End-to-end demo: launch Electron + real backend, upload the sample video
# through the same /api/upload the web UI uses, wait for the job, screenshot.
set -u
cd "$(dirname "$0")/.."
REPO=$(cd ../.. && pwd)
LOG="$REPO/.demo.sh.log"
: > "$LOG"

cleanup() {
  ps -eo pid,args | grep -E 'electron \. --no-sandbox|venv/bin/python.*app\.py' \
    | grep -v grep | awk '{print $1}' | while read p; do kill "$p" 2>/dev/null; done
}
trap cleanup EXIT

echo "[1/5] Launching Electron + backend..." >> "$LOG"
env -u ELECTRON_RUN_AS_NODE -u NODE_OPTIONS npm start >> "$LOG" 2>&1 &

echo "[2/5] Finding backend port..." >> "$LOG"
PORT=""
for i in $(seq 1 40); do
  # Read the port straight from the backend process command line.
  PORT=$(ps -eo args | grep -oE 'app\.py --host 127\.0\.0\.1 --port [0-9]+' | grep -oE '[0-9]+$' | head -1)
  if [ -n "$PORT" ] && curl --noproxy '*' -s -m 2 "http://127.0.0.1:$PORT/api/info" 2>/dev/null | grep -q '"device"'; then
    break
  fi
  PORT=""
  sleep 2
done
echo "  backend port: $PORT" >> "$LOG"
if [ -z "$PORT" ]; then echo "FAILED: backend not found" | tee -a "$LOG"; exit 1; fi

echo "[3/5] Uploading sample video via /api/upload (same call as the UI)..." | tee -a "$LOG"
RESP=$(curl --noproxy '*' -s -F "video=@$REPO/assets/example/example.mp4" \
  -F "ckpt=" -F "steps=20" -F "seed=0" -F "cfg_scale=1.0" \
  -F "camera_mode=static" -F "vggt_interval=10" \
  "http://127.0.0.1:$PORT/api/upload")
echo "  response: $RESP" | tee -a "$LOG"
JOB_ID=$(echo "$RESP" | python3 -c "import json,sys; print(json.load(sys.stdin).get('job_id',''))" 2>/dev/null)
if [ -z "$JOB_ID" ]; then echo "FAILED: no job_id" | tee -a "$LOG"; exit 1; fi
echo "  job_id: $JOB_ID" | tee -a "$LOG"

echo "[4/5] Screenshot: job queued..." | tee -a "$LOG"
WID=$(xdotool search --name '^FlowHMR$' 2>/dev/null | head -1)
if [ -n "$WID" ]; then xdotool windowactivate "$WID" 2>/dev/null; sleep 1; import -window "$WID" "$REPO/linux-electron/demo-1-queued.png" 2>/dev/null; fi

echo "[5/5] Waiting for job to finish (poll /api/jobs/<id>)..." | tee -a "$LOG"
for i in $(seq 1 60); do
  STATUS=$(curl --noproxy '*' -s "http://127.0.0.1:$PORT/api/jobs/$JOB_ID" \
    | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('status','?'))" 2>/dev/null)
  PROG=$(curl --noproxy '*' -s "http://127.0.0.1:$PORT/api/jobs/$JOB_ID" \
    | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('progress',d.get('stage','')))" 2>/dev/null)
  echo "  poll $i: status=$STATUS progress=$PROG" | tee -a "$LOG"
  if [ "$STATUS" = "done" ]; then break; fi
  if [ "$STATUS" = "failed" ]; then echo "  JOB FAILED" | tee -a "$LOG"; break; fi
  sleep 3
done

sleep 2
if [ -n "$WID" ]; then xdotool windowactivate "$WID" 2>/dev/null; sleep 1; import -window "$WID" "$REPO/linux-electron/demo-2-done.png" 2>/dev/null; fi
echo "DONE. Screenshots: demo-1-queued.png, demo-2-done.png" | tee -a "$LOG"

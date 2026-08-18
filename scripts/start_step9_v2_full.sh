#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
session_name="wildfire-step9-v2-full"
progress_file="$project_root/artifacts/step9/v2_full_progress.json"
log_file="$project_root/artifacts/step9/v2_full_eo.log"

if tmux has-session -t "$session_name" 2>/dev/null; then
  printf 'background_job_status=RUNNING\nsession_name=%s\n' "$session_name"
  exit 0
fi

mkdir -p "$(dirname "$progress_file")"
touch "$log_file"
chmod 600 "$log_file"
tmux new-session -d -s "$session_name" \
  "cd '$project_root' && exec .venv/bin/python scripts/run_step9_unattended.py --io-workers 8 --chunk-size 512 >> '$log_file' 2>&1"

printf 'background_job_status=RUNNING\nsession_name=%s\nprogress_file=%s\nlog_file=%s\n' \
  "$session_name" "$progress_file" "$log_file"

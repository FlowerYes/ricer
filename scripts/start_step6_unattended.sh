#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
session_name="wildfire-step6-eo"
progress_file="$project_root/artifacts/step6/unattended_progress.json"
log_file="$project_root/artifacts/step6/unattended_eo.log"

if tmux has-session -t "$session_name" 2>/dev/null; then
  printf 'background_job_status=RUNNING\nsession_name=%s\n' "$session_name"
  exit 0
fi

credential_dir="$(mktemp -d /tmp/wildfire-step6-credentials.XXXXXX)"
chmod 700 "$credential_dir"
credential_fifo="$credential_dir/credentials"
mkfifo "$credential_fifo"
chmod 600 "$credential_fifo"
cleanup() {
  rm -f "$credential_fifo"
  rmdir "$credential_dir" 2>/dev/null || true
}
trap cleanup EXIT

mkdir -p "$(dirname "$progress_file")"
touch "$log_file"
chmod 600 "$log_file"
tmux new-session -d -s "$session_name" \
  "cd '$project_root' && exec .venv/bin/python scripts/run_step6_unattended.py --credential-fifo '$credential_fifo' >> '$log_file' 2>&1"

printf 'Earthdata username: ' >&2
IFS= read -r -s earthdata_user
printf '\nEarthdata password: ' >&2
IFS= read -r -s earthdata_password
printf '\n' >&2
printf '%s\n%s\n' "$earthdata_user" "$earthdata_password" > "$credential_fifo"
unset earthdata_user earthdata_password

trap - EXIT
printf 'background_job_status=RUNNING\nsession_name=%s\nprogress_file=%s\nlog_file=%s\n' \
  "$session_name" "$progress_file" "$log_file"

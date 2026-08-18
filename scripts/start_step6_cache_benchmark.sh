#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
benchmark_mode="${1:-}"
credential_dir="$(mktemp -d /tmp/wildfire-step6-benchmark-credentials.XXXXXX)"
chmod 700 "$credential_dir"
credential_fifo="$credential_dir/credentials"
mkfifo "$credential_fifo"
chmod 600 "$credential_fifo"
cleanup() {
  rm -f "$credential_fifo"
  rmdir "$credential_dir" 2>/dev/null || true
}
trap cleanup EXIT

benchmark_args=(--credential-fifo "$credential_fifo" --rows 12)
if [[ -n "$benchmark_mode" ]]; then
  benchmark_args+=(--modes "$benchmark_mode")
fi
"$project_root/.venv/bin/python" "$project_root/scripts/run_step6_cache_benchmark_supervisor.py" \
  "${benchmark_args[@]}" &
benchmark_pid=$!
printf 'Earthdata username: ' >&2
IFS= read -r -s earthdata_user
printf '\nEarthdata password: ' >&2
IFS= read -r -s earthdata_password
printf '\n' >&2
printf '%s\n%s\n' "$earthdata_user" "$earthdata_password" > "$credential_fifo"
unset earthdata_user earthdata_password
wait "$benchmark_pid"

"""Compact, secret-free progress snapshots for unattended Step 6 retrieval."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from prithvi.grouped_cmr import atomic_json


def _catalog_metrics(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    path = root / config["catalog"]["grouped_access_metrics_output"]
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return dict(payload.get("cumulative_metrics", payload.get("run_metrics", {})))


def progress_snapshot(
    state: Any,
    root: Path,
    config: dict[str, Any],
    status: str,
    *,
    last_error: str | None = None,
    minimum_year: int | None = None,
) -> dict[str, Any]:
    """Build a compact snapshot without changing retrieval state."""

    scope = "" if minimum_year is None else " WHERE year>=?"
    scope_parameters: tuple[Any, ...] = () if minimum_year is None else (int(minimum_year),)
    counts = {
        str(row["status"]): int(row["count"])
        for row in state.execute(
            f"SELECT status,count(*) AS count FROM row_state{scope} GROUP BY status",
            scope_parameters,
        )
    }
    terminally_ineligible = int(counts.get("terminal_ineligible", 0))
    embeddings_complete = int(counts.get("embedding_complete", 0))
    retryable_failures = int(counts.get("retryable_failure", 0))
    rows_assessed = terminally_ineligible + embeddings_complete + retryable_failures
    qa_scope = "" if minimum_year is None else " WHERE rs.year>=?"
    qa_rows = int(state.execute(
        f"""SELECT count(DISTINCT qa.source_row_id) FROM candidate_qa qa
            JOIN row_state rs USING(source_row_id){qa_scope}""",
        scope_parameters,
    ).fetchone()[0])
    reused_rows = int(state.execute(
        """SELECT count(*) FROM row_state WHERE provenance_source='reused_validated_step5'"""
        + ("" if minimum_year is None else " AND year>=?"),
        scope_parameters,
    ).fetchone()[0])
    cache_row = state.execute(
        f"""SELECT count(*) AS qa_count,
                  coalesce(sum(fmask_cache_hit),0) AS fmask_hits,
                  coalesce(sum(six_band_cache_hit),0) AS six_hits,
                  sum(CASE WHEN six_band_seconds>0 OR six_band_cache_hit=1 THEN 1 ELSE 0 END)
                    AS band_attempts
           FROM candidate_qa qa JOIN row_state rs USING(source_row_id){qa_scope}""",
        scope_parameters,
    ).fetchone()
    cache_hits = int(cache_row["fmask_hits"]) + int(cache_row["six_hits"])
    cache_misses = (
        int(cache_row["qa_count"]) - int(cache_row["fmask_hits"])
        + int(cache_row["band_attempts"] or 0) - int(cache_row["six_hits"])
    )
    recent_scope = "" if minimum_year is None else " AND rs.year>=?"
    recent = state.execute(
        f"""SELECT count(*) AS n,coalesce(sum(total_seconds),0) AS seconds
            FROM (SELECT rm.total_seconds FROM row_metrics rm
                  JOIN row_state rs USING(source_row_id)
                  WHERE rm.outcome IN ('terminal_ineligible','embedding_complete')
                  {recent_scope} ORDER BY rm.rowid DESC LIMIT 100)""",
        scope_parameters,
    ).fetchone()
    throughput = None
    if int(recent["n"]) and float(recent["seconds"]) > 0:
        throughput = 3600.0 * int(recent["n"]) / float(recent["seconds"])
    rows_total = int(state.execute(
        f"SELECT count(*) FROM row_state{scope}", scope_parameters
    ).fetchone()[0])
    eta_hours = None
    if throughput and throughput > 0:
        eta_hours = max(0, rows_total - terminally_ineligible - embeddings_complete) / throughput
    checkpoint = state.execute(
        """SELECT max(updated_at) FROM row_state
           WHERE status IN ('terminal_ineligible','embedding_complete')"""
        + ("" if minimum_year is None else " AND year>=?"),
        scope_parameters,
    ).fetchone()[0]
    if last_error is None:
        last_error = state.execute(
            """SELECT last_error_code FROM row_state
               WHERE status='retryable_failure' AND last_error_code IS NOT NULL
            """ + ("" if minimum_year is None else " AND year>=?")
            + " ORDER BY updated_at DESC LIMIT 1",
            scope_parameters,
        ).fetchone()
        last_error = None if last_error is None else str(last_error[0])
    catalog = _catalog_metrics(root, config)
    row_retries = int(state.execute(
        """SELECT count(*) FROM row_metrics rm JOIN row_state rs USING(source_row_id)
           WHERE rm.outcome='retryable_failure'"""
        + ("" if minimum_year is None else " AND rs.year>=?"),
        scope_parameters,
    ).fetchone()[0])
    error_count = int(state.execute(
        """SELECT count(*) FROM candidate_qa qa JOIN row_state rs USING(source_row_id)
           WHERE qa.status='transient_asset_error'"""
        + ("" if minimum_year is None else " AND rs.year>=?"),
        scope_parameters,
    ).fetchone()[0])
    throttle_count = int(state.execute(
        """SELECT count(*) FROM candidate_qa qa JOIN row_state rs USING(source_row_id)
           WHERE lower(coalesce(qa.reason_code,'')) LIKE '%429%'"""
        + ("" if minimum_year is None else " AND rs.year>=?"),
        scope_parameters,
    ).fetchone()[0])
    bytes_transferred = int(state.execute(
        """SELECT coalesce(sum(rm.bytes_read),0) FROM row_metrics rm
           JOIN row_state rs USING(source_row_id) WHERE 1=1"""
        + ("" if minimum_year is None else " AND rs.year>=?"),
        scope_parameters,
    ).fetchone()[0])
    requests = cache_misses + 5 * max(0, int(cache_row["band_attempts"] or 0) - int(cache_row["six_hits"]))
    return {
        "status": status,
        "rows_total": rows_total,
        "rows_assessed": rows_assessed,
        "EO_eligible": embeddings_complete,
        "terminally_ineligible": terminally_ineligible,
        "retryable_failures": retryable_failures,
        "Fmask_complete": qa_rows + reused_rows,
        "embeddings_complete": embeddings_complete,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "CMR_requests": int(catalog.get("request_count", 0)),
        "HTTP_429s": int(catalog.get("http_429_count", 0)),
        "retries": int(catalog.get("retry_count", 0)) + row_retries,
        "current_throughput_rows_per_hour": throughput,
        "ETA_hours": eta_hours,
        "requests": requests,
        "errors": error_count,
        "throttles": throttle_count,
        "current_rows_per_hour": throughput,
        "bytes_transferred": bytes_transferred,
        "last_successful_checkpoint": checkpoint,
        "last_error": last_error,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "contains_credentials": False,
    }


def write_progress(
    state: Any,
    root: Path,
    config: dict[str, Any],
    status: str,
    *,
    last_error: str | None = None,
    minimum_year: int | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    snapshot = progress_snapshot(
        state,
        root,
        config,
        status,
        last_error=last_error,
        minimum_year=minimum_year,
    )
    target = output_path or root / config["outputs"]["unattended_progress"]
    atomic_json(target, snapshot)
    return snapshot

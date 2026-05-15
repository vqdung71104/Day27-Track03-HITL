"""Bonus — confidence calibration report from `audit_events`.

Usage:
    uv run python -m audit.calibration
    uv run python -m audit.calibration --json

The report compares the model's confidence buckets with human decisions. It is
intended for post-hoc calibration: if humans frequently reject high-confidence
reviews, the thresholds or prompt should be tightened.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any

from rich.console import Console
from rich.table import Table

from common.db import db_conn


BUCKETS = [
    (0.0, 0.58, "<58% escalate"),
    (0.58, 0.73, "58-72% approval"),
    (0.73, 1.01, ">=73% auto"),
]


async def calibration_rows() -> list[dict[str, Any]]:
    async with db_conn() as conn:
        rows: list[dict[str, Any]] = []
        for low, high, label in BUCKETS:
            async with conn.execute(
                """
                SELECT COUNT(*) AS n,
                       AVG(confidence) AS avg_conf,
                       SUM(CASE WHEN decision IN ('approve', 'auto', 'edit', 'escalate') THEN 1 ELSE 0 END) AS positive,
                       SUM(CASE WHEN decision = 'reject' THEN 1 ELSE 0 END) AS rejected,
                       SUM(CASE WHEN decision = 'auto' THEN 1 ELSE 0 END) AS auto_count,
                       SUM(CASE WHEN decision = 'edit' THEN 1 ELSE 0 END) AS edit_count
                  FROM audit_events
                 WHERE action IN ('route', 'human_approval', 'auto_approve', 'commit')
                   AND confidence >= ?
                   AND confidence < ?
                """,
                (low, high),
            ) as cur:
                r = dict(await cur.fetchone())
            n = int(r["n"] or 0)
            positive = int(r["positive"] or 0)
            rows.append(
                {
                    "bucket": label,
                    "events": n,
                    "avg_confidence": float(r["avg_conf"] or 0.0),
                    "positive_rate": (positive / n) if n else 0.0,
                    "rejected": int(r["rejected"] or 0),
                    "auto": int(r["auto_count"] or 0),
                    "edit": int(r["edit_count"] or 0),
                }
            )
    return rows


async def print_report(as_json: bool = False) -> None:
    rows = await calibration_rows()
    if as_json:
        print(json.dumps(rows, indent=2))
        return

    console = Console()
    table = Table(title="Confidence calibration from audit_events")
    for col in ("bucket", "events", "avg_confidence", "positive_rate", "rejected", "auto", "edit"):
        table.add_column(col)
    for r in rows:
        table.add_row(
            r["bucket"],
            str(r["events"]),
            f"{r['avg_confidence']:.1%}",
            f"{r['positive_rate']:.1%}",
            str(r["rejected"]),
            str(r["auto"]),
            str(r["edit"]),
        )
    console.print(table)
    console.print(
        "\n[dim]Interpretation: positive_rate below avg_confidence suggests over-confidence; "
        "positive_rate above avg_confidence suggests under-confidence.[/dim]"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args()
    asyncio.run(print_report(as_json=args.json))


if __name__ == "__main__":
    main()

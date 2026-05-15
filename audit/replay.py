"""Replay a review session from the audit trail.

Usage:
    uv run python -m audit.replay --thread <thread_id>
    uv run python -m audit.replay --list

The script reads `audit_events` (human-readable timeline). LangGraph's
SqliteSaver checkpoint tables live in the same .db file but are queried by the
LangGraph runtime and the bonus time-travel helper, not by this replay tool.
"""

from __future__ import annotations

import argparse
import asyncio
from typing import Any

from rich.console import Console
from rich.table import Table

from common.db import db_conn, replay_events


RISK_COLOR = {"low": "green", "med": "yellow", "high": "red"}
RISK_RANK = {"low": 1, "med": 2, "high": 3}


async def recent_threads(limit: int = 25) -> list[dict[str, Any]]:
    """Return recent audit sessions as dictionaries for CLI and Streamlit."""
    async with db_conn() as conn:
        async with conn.execute(
            """
            SELECT thread_id,
                   pr_url,
                   MIN(timestamp) AS started,
                   MAX(timestamp) AS last_event,
                   MAX(CASE risk_level WHEN 'high' THEN 3 WHEN 'med' THEN 2 ELSE 1 END) AS worst_rank,
                   COUNT(*) AS events,
                   (SELECT action
                      FROM audit_events e2
                     WHERE e2.thread_id = audit_events.thread_id
                       AND e2.pr_url = audit_events.pr_url
                     ORDER BY e2.id DESC
                     LIMIT 1) AS last_action,
                   (SELECT decision
                      FROM audit_events e3
                     WHERE e3.thread_id = audit_events.thread_id
                       AND e3.pr_url = audit_events.pr_url
                     ORDER BY e3.id DESC
                     LIMIT 1) AS last_decision
              FROM audit_events
             GROUP BY thread_id, pr_url
             ORDER BY MAX(timestamp) DESC
             LIMIT ?
            """,
            (limit,),
        ) as cur:
            rows = await cur.fetchall()

    out: list[dict[str, Any]] = []
    for r in rows:
        row = dict(r)
        rank = int(row.pop("worst_rank") or 1)
        row["worst_risk"] = {v: k for k, v in RISK_RANK.items()}.get(rank, "low")
        out.append(row)
    return out


async def list_threads() -> None:
    console = Console()
    rows = await recent_threads(limit=25)

    table = Table(title="Recent review sessions")
    for col in ("thread_id", "pr_url", "started", "last_event", "worst_risk", "events", "last_action", "last_decision"):
        table.add_column(col)
    for r in rows:
        table.add_row(
            str(r["thread_id"]),
            str(r["pr_url"]),
            str(r["started"]),
            str(r["last_event"]),
            str(r["worst_risk"]),
            str(r["events"]),
            str(r.get("last_action") or "-"),
            str(r.get("last_decision") or "-"),
        )
    console.print(table)


async def replay(thread_id: str) -> None:
    console = Console()
    events = await replay_events(thread_id)

    if not events:
        console.print(f"[red]No events found for thread {thread_id}[/red]")
        return

    console.rule(f"[bold]Replay {thread_id}")
    for ev in events:
        risk = ev["risk_level"]
        risk_colored = f"[{RISK_COLOR.get(risk, 'white')}]{risk:<4}[/]"
        reviewer = ev["reviewer_id"] or "-"
        reason = (ev["reason"] or "")[:100]
        console.print(
            f"[dim]{ev['timestamp']}[/dim]  "
            f"[cyan]{ev['action']:<24}[/cyan] "
            f"conf=[bold]{ev['confidence']:.2f}[/bold] "
            f"risk={risk_colored} "
            f"decision=[magenta]{ev['decision']:<10}[/magenta] "
            f"reviewer={reviewer:<14} "
            f"{ev['execution_time_ms']:>5}ms  "
            f"[dim]{reason}[/dim]"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--thread", help="Replay one thread by id")
    parser.add_argument("--list", action="store_true", help="List recent threads")
    args = parser.parse_args()

    if args.list:
        asyncio.run(list_threads())
    elif args.thread:
        asyncio.run(replay(args.thread))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

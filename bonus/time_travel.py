"""Bonus — LangGraph time-travel helper.

Examples:
    uv run python -m bonus.time_travel --thread <thread_id> --list
    uv run python -m bonus.time_travel --thread <thread_id> --checkpoint <checkpoint_id> \
        --resume-json '{"choice":"reject","feedback":"Trying the reject branch"}'

`--list` shows every checkpoint for a thread. `--checkpoint` + `--resume-json`
resumes/forks from a selected checkpoint with a different reviewer answer so you
can compare outcomes in `audit_events`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import uuid
from typing import Any

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from rich.console import Console
from rich.table import Table

from common.db import db_path
from exercises.exercise_4_audit import build_graph


console = Console()


async def _graph():
    cp_cm = AsyncSqliteSaver.from_conn_string(db_path())
    cp = await cp_cm.__aenter__()
    await cp.setup()
    return cp_cm, build_graph(cp, require_escalation_confirmation=True)


def _snapshot_row(snapshot) -> dict[str, Any]:
    values = snapshot.values or {}
    metadata = snapshot.metadata or {}
    cfg = snapshot.config.get("configurable", {}) if snapshot.config else {}
    analysis = values.get("analysis")
    return {
        "checkpoint_id": cfg.get("checkpoint_id", ""),
        "step": metadata.get("step", ""),
        "source": metadata.get("source", ""),
        "next": ", ".join(snapshot.next or []),
        "decision": values.get("decision", ""),
        "human_choice": values.get("human_choice", ""),
        "final_action": values.get("final_action", ""),
        "confidence": getattr(analysis, "confidence", None),
    }


async def list_checkpoints(thread_id: str) -> list[dict[str, Any]]:
    async with AsyncSqliteSaver.from_conn_string(db_path()) as cp:
        await cp.setup()
        graph = build_graph(cp, require_escalation_confirmation=True)
        cfg = {"configurable": {"thread_id": thread_id}}
        return [_snapshot_row(s) async for s in graph.aget_state_history(cfg)]


async def print_checkpoints(thread_id: str) -> None:
    rows = await list_checkpoints(thread_id)
    if not rows:
        console.print(f"[red]No checkpoints found for thread {thread_id}[/red]")
        return
    table = Table(title=f"Checkpoints for {thread_id}")
    for col in ("checkpoint_id", "step", "source", "next", "decision", "human_choice", "final_action", "confidence"):
        table.add_column(col)
    for r in rows:
        conf = "" if r["confidence"] is None else f"{r['confidence']:.0%}"
        table.add_row(
            str(r["checkpoint_id"]),
            str(r["step"]),
            str(r["source"]),
            str(r["next"]),
            str(r["decision"]),
            str(r["human_choice"]),
            str(r["final_action"]),
            conf,
        )
    console.print(table)


async def resume_from_checkpoint(thread_id: str, checkpoint_id: str, resume_value: Any, fork_thread_id: str | None) -> None:
    # LangGraph addresses a historical checkpoint with both thread_id and checkpoint_id.
    # Supplying a new checkpoint_ns lets the resumed path be compared without losing the
    # original timeline. We also attach a new logical thread_id inside state when provided.
    async with AsyncSqliteSaver.from_conn_string(db_path()) as cp:
        await cp.setup()
        graph = build_graph(cp, require_escalation_confirmation=True)
        cfg = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_id": checkpoint_id,
            }
        }
        if fork_thread_id:
            cfg["configurable"]["checkpoint_ns"] = f"fork-{fork_thread_id}"

        console.print(f"[dim]Resuming checkpoint {checkpoint_id} from thread {thread_id}[/dim]")
        result = await graph.ainvoke(Command(resume=resume_value), cfg)
        while "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            console.print(f"[yellow]Another interrupt is pending:[/yellow] {payload.get('kind')}")
            console.print_json(data=payload)
            raise SystemExit("Provide another --resume-json value for the next interrupt.")
        console.print("[green]Fork/resume completed.[/green]")
        console.print_json(data={k: str(v) for k, v in result.items() if k != "pr_diff"})


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--thread", required=True, help="Original LangGraph thread_id")
    parser.add_argument("--list", action="store_true", help="List checkpoints")
    parser.add_argument("--checkpoint", help="Checkpoint id to resume from")
    parser.add_argument("--resume-json", help="JSON value passed to Command(resume=...)")
    parser.add_argument(
        "--fork-thread",
        default=None,
        help="Optional label for a fork namespace. Defaults to a generated id when resuming.",
    )
    args = parser.parse_args()

    if args.list or not args.checkpoint:
        asyncio.run(print_checkpoints(args.thread))
        return

    if not args.resume_json:
        raise SystemExit("--resume-json is required with --checkpoint")
    resume_value = json.loads(args.resume_json)
    fork_thread = args.fork_thread or str(uuid.uuid4())[:8]
    asyncio.run(resume_from_checkpoint(args.thread, args.checkpoint, resume_value, fork_thread))


if __name__ == "__main__":
    main()

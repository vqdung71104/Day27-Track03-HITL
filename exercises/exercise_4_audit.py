"""Exercise 4 — Structured SQLite audit trail + durable checkpointer.

Zero setup: SQLite stores LangGraph checkpoints and the human-readable
`audit_events` table in one file (`./hitl_audit.db`).

Implemented features:
1. Durable graph resume with AsyncSqliteSaver.
2. Structured AuditEntry rows for every meaningful node/event.
3. Streamlit-compatible interrupt payloads.
4. Bonus auto-edit: `edit` asks the LLM to rewrite the review, then commits.
5. Bonus final confirmation after escalation synthesis for the web UI.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time
import uuid
from typing import Any

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from rich.console import Console
from rich.panel import Panel

from common.db import db_path, write_audit_event
from common.github import fetch_pr, post_review_comment
from common.review import (
    analyze_pr_async,
    auto_edit_review_async,
    normalize_human_response,
    render_comment_body,
    summarize_answers,
    synthesize_review_async,
)
from common.schemas import (
    AUTO_APPROVE_THRESHOLD,
    ESCALATE_THRESHOLD,
    AuditEntry,
    ReviewState,
    risk_level_for,
)


console = Console()
AGENT_ID = "pr-review-agent@v0.1"


def reviewer_id() -> str | None:
    """Best-effort reviewer id for audit rows.

    Streamlit has no built-in GitHub auth in this lab, so we allow `.env` to set
    REVIEWER_ID or GITHUB_USER. The CLI falls back to the local OS user only as a
    convenience label.
    """
    return os.environ.get("REVIEWER_ID") or os.environ.get("GITHUB_USER") or os.environ.get("USER")


async def audit(state: ReviewState, entry: AuditEntry) -> None:
    """Write one structured AuditEntry row to the `audit_events` table."""
    await write_audit_event(thread_id=state["thread_id"], pr_url=state["pr_url"], entry=entry)


def _entry(
    *,
    action: str,
    confidence: float,
    decision: str,
    reason: str | None,
    execution_time_ms: int,
    reviewer: str | None = None,
    risk_level: str | None = None,
) -> AuditEntry:
    return AuditEntry(
        agent_id=AGENT_ID,
        action=action,
        confidence=max(0.0, min(1.0, confidence)),
        risk_level=risk_level or risk_level_for(confidence),
        reviewer_id=reviewer,
        decision=decision,
        reason=reason,
        execution_time_ms=max(0, execution_time_ms),
    )


def _elapsed_ms(t0: float) -> int:
    return int((time.monotonic() - t0) * 1000)


async def node_fetch_pr(state: ReviewState) -> dict:
    console.print("[cyan]→ fetch_pr[/cyan]")
    t0 = time.monotonic()
    with console.status("[dim]Fetching PR from GitHub...[/dim]"):
        pr = fetch_pr(state["pr_url"])
    console.print(f"  [green]✓[/green] {len(pr.files_changed)} files, head {pr.head_sha[:7]}")
    await audit(
        state,
        _entry(
            action="fetch_pr",
            confidence=0.0,
            risk_level="med",
            decision="pending",
            reason=f"Fetched {len(pr.files_changed)} files, head={pr.head_sha[:7]}",
            execution_time_ms=_elapsed_ms(t0),
        ),
    )
    return {
        "pr_title": pr.title,
        "pr_author": pr.author,
        "pr_diff": pr.diff,
        "pr_files": pr.files_changed,
        "pr_head_sha": pr.head_sha,
    }


async def node_analyze(state: ReviewState) -> dict:
    console.print("[cyan]→ analyze[/cyan]")
    t0 = time.monotonic()
    with console.status("[dim]LLM reviewing the diff...[/dim]"):
        a = await analyze_pr_async(state)
    console.print(
        f"  [green]✓[/green] confidence={a.confidence:.0%}, "
        f"{len(a.comments)} comment(s), {len(a.escalation_questions)} question(s)"
    )
    await audit(
        state,
        _entry(
            action="analyze",
            confidence=a.confidence,
            decision="pending",
            reason=a.confidence_reasoning,
            execution_time_ms=_elapsed_ms(t0),
        ),
    )
    return {"analysis": a}


async def node_route(state: ReviewState) -> dict:
    console.print("[cyan]→ route[/cyan]")
    t0 = time.monotonic()
    c = state["analysis"].confidence
    if c >= AUTO_APPROVE_THRESHOLD:
        decision = "auto_approve"
        audit_decision = "auto"
    elif c < ESCALATE_THRESHOLD:
        decision = "escalate"
        audit_decision = "escalate"
    else:
        decision = "human_approval"
        audit_decision = "pending"
    console.print(f"  [green]✓[/green] decision=[bold]{decision}[/bold] (confidence={c:.0%})")
    await audit(
        state,
        _entry(
            action="route",
            confidence=c,
            decision=audit_decision,
            reason=f"Routed to {decision} using thresholds auto>={AUTO_APPROVE_THRESHOLD:.2f}, escalate<{ESCALATE_THRESHOLD:.2f}.",
            execution_time_ms=_elapsed_ms(t0),
        ),
    )
    return {"decision": decision}


async def node_human_approval_pending(state: ReviewState) -> dict:
    """Audit the pending approval before entering the interrupt node.

    This is intentionally split from `node_human_approval` because LangGraph
    re-runs an interrupted node after resume. Keeping side effects in a separate
    completed node avoids duplicate pending audit rows.
    """
    t0 = time.monotonic()
    a = state["analysis"]
    await audit(
        state,
        _entry(
            action="human_approval",
            confidence=a.confidence,
            decision="pending",
            reason=f"Waiting for reviewer approval ({state.get('approval_stage') or 'initial_review'}).",
            execution_time_ms=_elapsed_ms(t0),
        ),
    )
    return {"approval_stage": state.get("approval_stage") or "initial_review"}


async def node_escalation_final_approval_pending(state: ReviewState) -> dict:
    t0 = time.monotonic()
    a = state["analysis"]
    await audit(
        state,
        _entry(
            action="human_approval",
            confidence=a.confidence,
            decision="pending",
            reason="Waiting for final confirmation after escalation synthesis.",
            execution_time_ms=_elapsed_ms(t0),
        ),
    )
    return {"approval_stage": "refined_after_escalation"}


async def node_human_approval(state: ReviewState) -> dict:
    console.print("[cyan]→ human_approval[/cyan]")
    t0 = time.monotonic()
    a = state["analysis"]
    stage = state.get("approval_stage") or "initial_review"
    resp: Any = interrupt(
        {
            "kind": "approval_request",
            "stage": stage,
            "pr_url": state["pr_url"],
            "confidence": a.confidence,
            "confidence_reasoning": a.confidence_reasoning,
            "summary": a.summary,
            "risk_factors": a.risk_factors,
            "comments": [c.model_dump() for c in a.comments],
            "diff_preview": state["pr_diff"][:4000],
        }
    )
    parsed = normalize_human_response(resp)
    await audit(
        state,
        _entry(
            action="human_approval",
            confidence=a.confidence,
            decision=parsed["choice"],
            reviewer=reviewer_id(),
            reason=parsed.get("feedback") or f"Reviewer selected {parsed['choice']} at stage {stage}.",
            execution_time_ms=_elapsed_ms(t0),
        ),
    )
    return {"human_choice": parsed["choice"], "human_feedback": parsed.get("feedback")}


def _post(state: ReviewState) -> tuple[str, str]:
    body = render_comment_body(state)
    if os.environ.get("HITL_DRY_RUN", "").lower() in {"1", "true", "yes", "on"}:
        console.print("  [yellow]·[/yellow] HITL_DRY_RUN=1, not posting to GitHub")
        console.print(body)
        return "committed_dry_run", body
    try:
        post_review_comment(state["pr_url"], body)
        console.print(f"  [green]✓[/green] posted comment to {state['pr_url']}")
        return "committed", body
    except Exception as e:  # noqa: BLE001 - surface API errors in a lab-friendly way
        console.print(f"  [red]✗[/red] post failed: {e}")
        return "commit_failed", body


def _commit_decision(state: ReviewState, action: str) -> str:
    if action == "rejected":
        return "reject"
    if state.get("human_choice") == "edit":
        return "edit"
    if state.get("human_choice") == "approve":
        return "approve"
    if state.get("escalation_answers"):
        return "escalate"
    return "pending"


async def node_commit(state: ReviewState) -> dict:
    console.print("[cyan]→ commit[/cyan]")
    t0 = time.monotonic()
    a = state["analysis"]
    body: str | None = None

    if state.get("human_choice") == "reject":
        console.print("  [yellow]·[/yellow] reviewer rejected; no comment posted")
        action = "rejected"
    elif state.get("human_choice") in {"approve", "edit"} or state.get("escalation_answers"):
        action, body = _post(state)
        if state.get("human_choice") == "edit" and action.startswith("committed"):
            action = action.replace("committed", "committed_after_edit", 1)
        elif state.get("escalation_answers") and action.startswith("committed"):
            action = action.replace("committed", "committed_after_escalation", 1)
    else:
        console.print(f"  [yellow]·[/yellow] skipping comment (choice={state.get('human_choice')})")
        action = "rejected"

    await audit(
        state,
        _entry(
            action="commit",
            confidence=a.confidence,
            decision=_commit_decision(state, action),
            reviewer=reviewer_id() if state.get("human_choice") else None,
            reason=f"final_action={action}",
            execution_time_ms=_elapsed_ms(t0),
        ),
    )
    return {"final_action": action, "posted_comment_body": body}


async def node_auto_approve(state: ReviewState) -> dict:
    console.print("[cyan]→ auto_approve[/cyan]  [dim]high confidence — posting directly[/dim]")
    t0 = time.monotonic()
    a = state["analysis"]
    action, body = _post(state)
    final_action = action.replace("committed", "auto_committed", 1) if action.startswith("committed") else f"auto_{action}"
    await audit(
        state,
        _entry(
            action="auto_approve",
            confidence=a.confidence,
            decision="auto",
            reason=f"High-confidence route posted automatically; final_action={final_action}.",
            execution_time_ms=_elapsed_ms(t0),
        ),
    )
    return {"final_action": final_action, "posted_comment_body": body}


async def node_escalate_pending(state: ReviewState) -> dict:
    t0 = time.monotonic()
    a = state["analysis"]
    questions = a.escalation_questions or [
        "What is the intent of this PR?",
        "Are there migration, security, or production rollout concerns?",
    ]
    await audit(
        state,
        _entry(
            action="escalate",
            confidence=a.confidence,
            decision="escalate",
            reason=f"Waiting for reviewer answers to {len(questions)} escalation question(s).",
            execution_time_ms=_elapsed_ms(t0),
        ),
    )
    return {"approval_stage": "escalation", "escalation_answers": None}


async def node_escalate(state: ReviewState) -> dict:
    console.print("[cyan]→ escalate[/cyan]")
    t0 = time.monotonic()
    a = state["analysis"]
    questions = a.escalation_questions or [
        "What is the intent of this PR?",
        "Are there migration, security, or production rollout concerns?",
    ]
    answers = interrupt(
        {
            "kind": "escalation",
            "pr_url": state["pr_url"],
            "confidence": a.confidence,
            "confidence_reasoning": a.confidence_reasoning,
            "summary": a.summary,
            "risk_factors": a.risk_factors,
            "questions": questions,
            "diff_preview": state["pr_diff"][:4000],
        }
    )
    if not isinstance(answers, dict):
        answers = {"Reviewer response": str(answers)}
    await audit(
        state,
        _entry(
            action="escalate",
            confidence=a.confidence,
            decision="escalate",
            reviewer=reviewer_id(),
            reason=summarize_answers(answers),
            execution_time_ms=_elapsed_ms(t0),
        ),
    )
    return {"escalation_answers": answers}


async def node_synthesize(state: ReviewState) -> dict:
    console.print("[cyan]→ synthesize[/cyan]")
    t0 = time.monotonic()
    with console.status("[dim]LLM refining review with reviewer answers...[/dim]"):
        refined = await synthesize_review_async(state)
    console.print(f"  [green]✓[/green] refined confidence={refined.confidence:.0%}")
    await audit(
        state,
        _entry(
            action="synthesize",
            confidence=refined.confidence,
            decision="pending",
            reviewer=reviewer_id(),
            reason=refined.confidence_reasoning,
            execution_time_ms=_elapsed_ms(t0),
        ),
    )
    return {"analysis": refined, "approval_stage": "refined_after_escalation", "human_choice": None, "human_feedback": None}


async def node_auto_edit(state: ReviewState) -> dict:
    console.print("[cyan]→ auto_edit[/cyan]  [dim]rewriting review from human feedback[/dim]")
    t0 = time.monotonic()
    with console.status("[dim]LLM editing review...[/dim]"):
        edited = await auto_edit_review_async(state)
    console.print(f"  [green]✓[/green] edited review, confidence={edited.confidence:.0%}")
    await audit(
        state,
        _entry(
            action="auto_edit",
            confidence=edited.confidence,
            decision="edit",
            reviewer=reviewer_id(),
            reason=state.get("human_feedback") or "Reviewer chose edit; review rewritten by LLM.",
            execution_time_ms=_elapsed_ms(t0),
        ),
    )
    return {"analysis": edited}


def route_after_human(state: ReviewState) -> str:
    return "auto_edit" if state.get("human_choice") == "edit" else "commit"


def build_graph(checkpointer, *, require_escalation_confirmation: bool = True):
    g = StateGraph(ReviewState)
    for name, fn in [
        ("fetch_pr", node_fetch_pr),
        ("analyze", node_analyze),
        ("route", node_route),
        ("auto_approve", node_auto_approve),
        ("human_approval_pending", node_human_approval_pending),
        ("human_approval", node_human_approval),
        ("auto_edit", node_auto_edit),
        ("commit", node_commit),
        ("escalate_pending", node_escalate_pending),
        ("escalate", node_escalate),
        ("synthesize", node_synthesize),
        ("escalation_final_approval_pending", node_escalation_final_approval_pending),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "fetch_pr")
    g.add_edge("fetch_pr", "analyze")
    g.add_edge("analyze", "route")
    g.add_conditional_edges(
        "route",
        lambda s: s["decision"],
        {
            "auto_approve": "auto_approve",
            "human_approval": "human_approval_pending",
            "escalate": "escalate_pending",
        },
    )
    g.add_edge("auto_approve", END)

    g.add_edge("human_approval_pending", "human_approval")
    g.add_conditional_edges("human_approval", route_after_human, {"auto_edit": "auto_edit", "commit": "commit"})
    g.add_edge("auto_edit", "commit")
    g.add_edge("commit", END)

    g.add_edge("escalate_pending", "escalate")
    g.add_edge("escalate", "synthesize")
    if require_escalation_confirmation:
        g.add_edge("synthesize", "escalation_final_approval_pending")
        g.add_edge("escalation_final_approval_pending", "human_approval")
    else:
        g.add_edge("synthesize", "commit")

    return g.compile(checkpointer=checkpointer)


def handle_interrupt(payload: dict) -> Any:
    kind = payload["kind"]
    if kind == "approval_request":
        title = "Final confirmation" if payload.get("stage") == "refined_after_escalation" else "Approval request"
        console.print(
            Panel.fit(
                f"[bold]{payload['summary']}[/bold]\n\n[dim]{payload['confidence_reasoning']}[/dim]",
                title=f"{title} · conf={payload['confidence']:.0%}",
                border_style="green",
            )
        )
        for risk in payload.get("risk_factors", []):
            console.print(f"  [red]risk[/red] {risk}")
        for c in payload.get("comments", []):
            console.print(f"  [{c['severity']}] {c['file']}:{c.get('line') or '?'} — {c['body']}")
        choice = ""
        while choice not in {"approve", "reject", "edit"}:
            choice = console.input("approve/reject/edit? ").strip().lower()
        feedback = console.input("Feedback: ").strip() if choice != "approve" else ""
        return {"choice": choice, "feedback": feedback}

    if kind == "escalation":
        console.print(
            Panel.fit(
                f"[bold]{payload['summary']}[/bold]\n\n[dim]{payload['confidence_reasoning']}[/dim]",
                title=f"Escalation · conf={payload['confidence']:.0%}",
                border_style="yellow",
            )
        )
        if payload.get("risk_factors"):
            console.print("[red]Risk factors:[/red]")
            for risk in payload["risk_factors"]:
                console.print(f"  - {risk}")
        return {q: console.input(f"Q: {q}\nA: ").strip() for q in payload["questions"]}

    raise ValueError(f"Unknown interrupt kind: {kind}")


async def run(pr_url: str, thread_id: str | None, *, require_escalation_confirmation: bool = True):
    thread_id = thread_id or str(uuid.uuid4())
    console.rule("[bold]Exercise 4 — SQLite audit trail[/bold]")
    console.print(f"[dim]PR: {pr_url}[/dim]")
    console.print(f"[dim]thread_id = {thread_id}[/dim]\n")

    async with AsyncSqliteSaver.from_conn_string(db_path()) as cp:
        await cp.setup()
        app = build_graph(cp, require_escalation_confirmation=require_escalation_confirmation)
        cfg = {"configurable": {"thread_id": thread_id}}

        result = await app.ainvoke({"pr_url": pr_url, "thread_id": thread_id}, cfg)
        while "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            result = await app.ainvoke(Command(resume=handle_interrupt(payload)), cfg)

        console.rule("Final")
        console.print(f"final_action = {result.get('final_action')}")
        console.print(f"\n[dim]Replay:[/dim] uv run python -m audit.replay --thread {thread_id}")


def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument("--pr", required=True)
    p.add_argument("--thread", help="Resume/list under an existing thread id")
    p.add_argument(
        "--no-final-escalation-confirm",
        action="store_true",
        help="After escalation synthesis, post immediately instead of asking for final approval.",
    )
    args = p.parse_args()
    asyncio.run(
        run(
            args.pr,
            args.thread,
            require_escalation_confirmation=not args.no_final_escalation_confirm,
        )
    )


if __name__ == "__main__":
    main()

"""Exercise 3 — Escalation branch with reviewer Q&A.

When confidence is low, the agent does not ask a generic approve/reject
question. It asks specific clarifying questions, re-prompts the LLM with the
answers, and posts a refined review.
"""

from __future__ import annotations

import argparse
import os
import uuid

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from rich.console import Console
from rich.panel import Panel

from common.github import fetch_pr, post_review_comment
from common.review import (
    analyze_pr_sync,
    auto_edit_review_sync,
    normalize_human_response,
    render_comment_body,
    synthesize_review_sync,
)
from common.schemas import AUTO_APPROVE_THRESHOLD, ESCALATE_THRESHOLD, ReviewState


console = Console()


def node_fetch_pr(state: ReviewState) -> dict:
    console.print("[cyan]→ fetch_pr[/cyan]")
    with console.status("[dim]Fetching PR from GitHub...[/dim]"):
        pr = fetch_pr(state["pr_url"])
    console.print(f"  [green]✓[/green] {len(pr.files_changed)} files, head {pr.head_sha[:7]}")
    return {
        "pr_title": pr.title,
        "pr_author": pr.author,
        "pr_diff": pr.diff,
        "pr_files": pr.files_changed,
        "pr_head_sha": pr.head_sha,
    }


def node_analyze(state: ReviewState) -> dict:
    console.print("[cyan]→ analyze[/cyan]")
    with console.status("[dim]LLM reviewing the diff...[/dim]"):
        analysis = analyze_pr_sync(state)
    console.print(
        f"  [green]✓[/green] confidence={analysis.confidence:.0%}, "
        f"{len(analysis.escalation_questions)} question(s)"
    )
    return {"analysis": analysis}


def node_route(state: ReviewState) -> dict:
    console.print("[cyan]→ route[/cyan]")
    c = state["analysis"].confidence
    if c >= AUTO_APPROVE_THRESHOLD:
        decision = "auto_approve"
    elif c < ESCALATE_THRESHOLD:
        decision = "escalate"
    else:
        decision = "human_approval"
    console.print(f"  [green]✓[/green] decision=[bold]{decision}[/bold] (confidence={c:.0%})")
    return {"decision": decision}


def node_escalate(state: ReviewState) -> dict:
    """Ask the reviewer specific questions; return their answers in state."""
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
        }
    )
    return {"escalation_answers": answers}


def node_synthesize(state: ReviewState) -> dict:
    """Re-prompt LLM with the reviewer's answers and produce a refined review."""
    console.print("[cyan]→ synthesize[/cyan]")
    with console.status("[dim]LLM refining review with reviewer answers...[/dim]"):
        refined = synthesize_review_sync(state)
    console.print(f"  [green]✓[/green] refined confidence={refined.confidence:.0%}")
    return {"analysis": refined}


def node_human_approval(state: ReviewState) -> dict:
    a = state["analysis"]
    response = interrupt(
        {
            "kind": "approval_request",
            "stage": state.get("approval_stage") or "initial_review",
            "pr_url": state["pr_url"],
            "confidence": a.confidence,
            "confidence_reasoning": a.confidence_reasoning,
            "summary": a.summary,
            "risk_factors": a.risk_factors,
            "comments": [c.model_dump() for c in a.comments],
            "diff_preview": state["pr_diff"][:2000],
        }
    )
    parsed = normalize_human_response(response)
    return {"human_choice": parsed.get("choice"), "human_feedback": parsed.get("feedback")}


def _post(state: ReviewState, label: str) -> str:
    body = render_comment_body(state)
    if os.environ.get("HITL_DRY_RUN", "").lower() in {"1", "true", "yes", "on"}:
        console.print("  [yellow]·[/yellow] HITL_DRY_RUN=1, not posting to GitHub")
        console.print(body)
        return label + "_dry_run"
    try:
        post_review_comment(state["pr_url"], body)
        console.print(f"  [green]✓[/green] posted comment to {state['pr_url']}")
        return label
    except Exception as e:  # noqa: BLE001
        console.print(f"  [red]✗[/red] post failed: {e}")
        return "commit_failed"


def node_auto_edit(state: ReviewState) -> dict:
    console.print("[cyan]→ auto_edit[/cyan]")
    with console.status("[dim]LLM rewriting review from human feedback...[/dim]"):
        edited = auto_edit_review_sync(state)
    return {"analysis": edited}


def node_commit(state: ReviewState) -> dict:
    console.print("[cyan]→ commit[/cyan]")
    if state.get("human_choice") == "reject":
        console.print("  [yellow]·[/yellow] reviewer rejected; no comment posted")
        return {"final_action": "rejected"}
    if state.get("escalation_answers") or state.get("human_choice") in {"approve", "edit"}:
        label = "committed_after_escalation" if state.get("escalation_answers") else "committed"
        if state.get("human_choice") == "edit":
            label = "committed_after_edit"
        return {"final_action": _post(state, label), "posted_comment_body": render_comment_body(state)}
    console.print(f"  [yellow]·[/yellow] skipping comment (choice={state.get('human_choice')})")
    return {"final_action": "rejected"}


def node_auto_approve(state: ReviewState) -> dict:
    console.print("[cyan]→ auto_approve[/cyan]  [dim]high confidence — posting directly[/dim]")
    return {"final_action": _post(state, "auto_approved"), "posted_comment_body": render_comment_body(state)}


def route_after_human(state: ReviewState) -> str:
    return "auto_edit" if state.get("human_choice") == "edit" else "commit"


def build_graph():
    g = StateGraph(ReviewState)
    for name, fn in [
        ("fetch_pr", node_fetch_pr),
        ("analyze", node_analyze),
        ("route", node_route),
        ("auto_approve", node_auto_approve),
        ("human_approval", node_human_approval),
        ("auto_edit", node_auto_edit),
        ("commit", node_commit),
        ("escalate", node_escalate),
        ("synthesize", node_synthesize),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "fetch_pr")
    g.add_edge("fetch_pr", "analyze")
    g.add_edge("analyze", "route")
    g.add_conditional_edges(
        "route",
        lambda s: s["decision"],
        {"auto_approve": "auto_approve", "human_approval": "human_approval", "escalate": "escalate"},
    )
    g.add_edge("auto_approve", END)
    g.add_conditional_edges("human_approval", route_after_human, {"auto_edit": "auto_edit", "commit": "commit"})
    g.add_edge("auto_edit", "commit")
    g.add_edge("commit", END)
    g.add_edge("escalate", "synthesize")
    g.add_edge("synthesize", "commit")
    return g.compile(checkpointer=MemorySaver())


def handle_interrupt(payload: dict):
    kind = payload["kind"]
    if kind == "approval_request":
        console.print(
            Panel.fit(
                payload["summary"],
                title=f"Approve? conf={payload['confidence']:.0%}",
                border_style="green",
            )
        )
        choice = ""
        while choice not in {"approve", "reject", "edit"}:
            choice = console.input("approve/reject/edit? ").strip().lower()
        return {"choice": choice, "feedback": console.input("Feedback: ").strip()}
    if kind == "escalation":
        console.print(
            Panel.fit(
                payload["summary"],
                title=f"Escalation conf={payload['confidence']:.0%}",
                border_style="yellow",
            )
        )
        if payload.get("risk_factors"):
            console.print("[red]Risk factors:[/red]")
            for risk in payload["risk_factors"]:
                console.print(f"  - {risk}")
        return {q: console.input(f"Q: {q}\nA: ").strip() for q in payload["questions"]}
    raise ValueError(kind)


def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument("--pr", required=True)
    args = p.parse_args()

    console.rule("[bold]Exercise 3 — escalation with reviewer Q&A[/bold]")
    console.print(f"[dim]PR: {args.pr}[/dim]\n")

    app = build_graph()
    thread_id = str(uuid.uuid4())
    cfg = {"configurable": {"thread_id": thread_id}}
    console.print(f"[dim]thread_id = {thread_id}[/dim]\n")

    result = app.invoke({"pr_url": args.pr, "thread_id": thread_id}, cfg)
    while "__interrupt__" in result:
        result = app.invoke(Command(resume=handle_interrupt(result["__interrupt__"][0].value)), cfg)

    console.rule("Final")
    console.print(f"final_action = {result.get('final_action')}")
    if "analysis" in result:
        console.print(f"final confidence = {result['analysis'].confidence:.0%}")


if __name__ == "__main__":
    main()

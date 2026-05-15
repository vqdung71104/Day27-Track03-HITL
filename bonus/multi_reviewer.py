"""Bonus — multi-reviewer fan-out escalation with LangGraph Send.

This is an optional CLI/demo graph that escalates the same question set to two
(or more) reviewers, waits for all answers, then synthesizes one combined review.

Usage:
    uv run python -m bonus.multi_reviewer --pr https://github.com/VinUni-AI20k/PR-Demo/pull/2 \
        --reviewer alice --reviewer bob

The graph uses `Send` in `fanout_reviewers()` and an Annotated list reducer to
collect all reviewer answers before synthesis.
"""

from __future__ import annotations

import argparse
import operator
import os
import uuid
from typing import Annotated, Any, TypedDict

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
try:  # LangGraph versions have exposed Send from both modules.
    from langgraph.types import Command, Send, interrupt
except ImportError:  # pragma: no cover
    from langgraph.constants import Send
    from langgraph.types import Command, interrupt
from langgraph.graph import END, START, StateGraph
from rich.console import Console
from rich.panel import Panel

from common.github import fetch_pr, post_review_comment
from common.review import analyze_pr_sync, render_comment_body, synthesize_review_sync
from common.schemas import ESCALATE_THRESHOLD, PRAnalysis, ReviewState


console = Console()


class MultiReviewState(TypedDict, total=False):
    pr_url: str
    thread_id: str
    reviewer_ids: list[str]
    reviewer_id: str
    pr_title: str
    pr_author: str
    pr_diff: str
    pr_files: list[str]
    pr_head_sha: str
    analysis: PRAnalysis
    questions: list[str]
    needs_fanout: bool
    reviewer_answers: Annotated[list[dict[str, Any]], operator.add]
    escalation_answers: dict[str, str]
    final_action: str
    posted_comment_body: str | None


def node_fetch_pr(state: MultiReviewState) -> dict:
    console.print("[cyan]→ fetch_pr[/cyan]")
    pr = fetch_pr(state["pr_url"])
    return {
        "pr_title": pr.title,
        "pr_author": pr.author,
        "pr_diff": pr.diff,
        "pr_files": pr.files_changed,
        "pr_head_sha": pr.head_sha,
        "reviewer_answers": [],
    }


def node_analyze(state: MultiReviewState) -> dict:
    console.print("[cyan]→ analyze[/cyan]")
    analysis = analyze_pr_sync(state)  # type: ignore[arg-type]
    return {"analysis": analysis}


def node_route(state: MultiReviewState) -> dict:
    confidence = state["analysis"].confidence
    needs = confidence < ESCALATE_THRESHOLD
    console.print(f"[cyan]→ route[/cyan] confidence={confidence:.0%} needs_fanout={needs}")
    return {"needs_fanout": needs}


def node_prepare_questions(state: MultiReviewState) -> dict:
    analysis = state["analysis"]
    questions = analysis.escalation_questions or [
        "What production/security context is missing for this PR?",
        "Which tests or rollout safeguards are required before approval?",
    ]
    return {"questions": questions}


def fanout_reviewers(state: MultiReviewState):
    reviewers = state.get("reviewer_ids") or ["reviewer-1", "reviewer-2"]
    return [
        Send(
            "ask_reviewer",
            {
                "pr_url": state["pr_url"],
                "thread_id": state["thread_id"],
                "reviewer_id": reviewer,
                "pr_title": state["pr_title"],
                "pr_diff": state["pr_diff"],
                "pr_files": state["pr_files"],
                "analysis": state["analysis"],
                "questions": state["questions"],
                "reviewer_answers": [],
            },
        )
        for reviewer in reviewers
    ]


def node_ask_reviewer(state: MultiReviewState) -> dict:
    reviewer = state["reviewer_id"]
    analysis = state["analysis"]
    answers = interrupt(
        {
            "kind": "multi_reviewer_escalation",
            "reviewer_id": reviewer,
            "pr_url": state["pr_url"],
            "confidence": analysis.confidence,
            "summary": analysis.summary,
            "risk_factors": analysis.risk_factors,
            "questions": state["questions"],
        }
    )
    return {"reviewer_answers": [{"reviewer_id": reviewer, "answers": answers}]}


def _combined_answers(state: MultiReviewState) -> dict[str, str]:
    combined: dict[str, str] = {}
    for item in state.get("reviewer_answers", []):
        rid = item.get("reviewer_id", "reviewer")
        for question, answer in (item.get("answers") or {}).items():
            combined[f"{rid}: {question}"] = str(answer)
    return combined


def node_synthesize_all(state: MultiReviewState) -> dict:
    console.print("[cyan]→ synthesize_all[/cyan]")
    combined = _combined_answers(state)
    review_state: ReviewState = {
        "pr_url": state["pr_url"],
        "thread_id": state["thread_id"],
        "pr_title": state["pr_title"],
        "pr_diff": state["pr_diff"],
        "pr_files": state["pr_files"],
        "analysis": state["analysis"],
        "escalation_answers": combined,
    }
    refined = synthesize_review_sync(review_state)
    review_state["analysis"] = refined
    body = render_comment_body(review_state)
    return {
        "analysis": refined,
        "escalation_answers": combined,
        "posted_comment_body": body,
        "final_action": "multi_reviewer_synthesized",
    }


def node_finish_without_fanout(state: MultiReviewState) -> dict:
    return {"final_action": "no_fanout_needed"}


def route_needs_fanout(state: MultiReviewState) -> str:
    return "prepare_questions" if state.get("needs_fanout") else "finish_without_fanout"


def build_graph():
    g = StateGraph(MultiReviewState)
    g.add_node("fetch_pr", node_fetch_pr)
    g.add_node("analyze", node_analyze)
    g.add_node("route", node_route)
    g.add_node("prepare_questions", node_prepare_questions)
    g.add_node("ask_reviewer", node_ask_reviewer)
    g.add_node("synthesize_all", node_synthesize_all)
    g.add_node("finish_without_fanout", node_finish_without_fanout)

    g.add_edge(START, "fetch_pr")
    g.add_edge("fetch_pr", "analyze")
    g.add_edge("analyze", "route")
    g.add_conditional_edges(
        "route",
        route_needs_fanout,
        {"prepare_questions": "prepare_questions", "finish_without_fanout": "finish_without_fanout"},
    )
    g.add_conditional_edges("prepare_questions", fanout_reviewers, ["ask_reviewer"])
    g.add_edge("ask_reviewer", "synthesize_all")
    g.add_edge("synthesize_all", END)
    g.add_edge("finish_without_fanout", END)
    return g.compile(checkpointer=MemorySaver())


def handle_interrupts(result: dict) -> Any:
    interrupts = result.get("__interrupt__", [])
    if not interrupts:
        return None
    # If LangGraph returns simultaneous interrupts, resume with an id->answer map.
    answers_by_id: dict[str, dict[str, str]] = {}
    single_answer: dict[str, str] | None = None
    for intr in interrupts:
        payload = intr.value
        reviewer = payload.get("reviewer_id", "reviewer")
        console.print(
            Panel.fit(
                payload.get("summary", ""),
                title=f"Questions for {reviewer}",
                border_style="yellow",
            )
        )
        answer = {q: console.input(f"[{reviewer}] Q: {q}\nA: ").strip() for q in payload.get("questions", [])}
        intr_id = getattr(intr, "id", None)
        if intr_id:
            answers_by_id[intr_id] = answer
        single_answer = answer
    return answers_by_id if len(answers_by_id) > 1 else single_answer


def maybe_post(pr_url: str, body: str | None) -> None:
    if not body:
        return
    if os.environ.get("HITL_DRY_RUN", "").lower() in {"1", "true", "yes", "on"}:
        console.print("[yellow]HITL_DRY_RUN=1, not posting multi-reviewer comment.[/yellow]")
        console.print(body)
        return
    post_review_comment(pr_url, body)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--pr", required=True)
    parser.add_argument("--reviewer", action="append", dest="reviewers", help="Reviewer id; pass twice or more")
    parser.add_argument("--post", action="store_true", help="Post synthesized multi-reviewer comment to GitHub")
    args = parser.parse_args()

    reviewers = args.reviewers or os.environ.get("REVIEWER_IDS", "reviewer-1,reviewer-2").split(",")
    reviewers = [r.strip() for r in reviewers if r.strip()]
    if len(reviewers) < 2:
        raise SystemExit("Provide at least two reviewers via --reviewer or REVIEWER_IDS")

    app = build_graph()
    thread_id = str(uuid.uuid4())
    cfg = {"configurable": {"thread_id": thread_id}}
    result = app.invoke(
        {"pr_url": args.pr, "thread_id": thread_id, "reviewer_ids": reviewers, "reviewer_answers": []},
        cfg,
    )
    while "__interrupt__" in result:
        resume_value = handle_interrupts(result)
        result = app.invoke(Command(resume=resume_value), cfg)

    console.rule("Multi-reviewer result")
    console.print(f"thread_id = {thread_id}")
    console.print(f"final_action = {result.get('final_action')}")
    if result.get("posted_comment_body"):
        console.print(result["posted_comment_body"])
    if args.post:
        maybe_post(args.pr, result.get("posted_comment_body"))


if __name__ == "__main__":
    main()

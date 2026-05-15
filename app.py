"""Exercise 5 — Streamlit approval UI for the HITL PR review agent.

Run with:
    uv run streamlit run app.py

The UI wraps the durable Exercise 4 graph and supports all three confidence
buckets plus bonus auto-edit and post-escalation final confirmation.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from audit.calibration import calibration_rows
from audit.replay import recent_threads
from common.db import db_path
from exercises.exercise_4_audit import build_graph


load_dotenv()


def run_async(coro):
    """Run a small async helper from Streamlit's synchronous script context."""
    return asyncio.run(coro)


# ─── Session state ─────────────────────────────────────────────────────────
DEFAULTS: dict[str, Any] = {
    "thread_id": None,
    "pr_url": "",
    "interrupt_payload": None,
    "final": None,
    "last_error": None,
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ─── Page setup ────────────────────────────────────────────────────────────
st.set_page_config(page_title="HITL PR Review", layout="wide")
st.title("HITL PR Review Agent")
st.caption("LangGraph interrupt() + durable SQLite audit trail + Streamlit reviewer UI")


# ─── Helpers ───────────────────────────────────────────────────────────────
async def load_checkpoints(thread_id: str) -> list[dict[str, Any]]:
    """Bonus time-travel preview: list LangGraph checkpoints for a thread."""
    rows: list[dict[str, Any]] = []
    async with AsyncSqliteSaver.from_conn_string(db_path()) as cp:
        await cp.setup()
        graph = build_graph(cp, require_escalation_confirmation=True)
        cfg = {"configurable": {"thread_id": thread_id}}
        async for snapshot in graph.aget_state_history(cfg):
            values = snapshot.values or {}
            metadata = snapshot.metadata or {}
            config = snapshot.config.get("configurable", {}) if snapshot.config else {}
            analysis = values.get("analysis")
            rows.append(
                {
                    "checkpoint_id": config.get("checkpoint_id", ""),
                    "step": metadata.get("step", ""),
                    "next": ", ".join(snapshot.next or []),
                    "decision": values.get("decision", ""),
                    "final_action": values.get("final_action", ""),
                    "confidence": f"{getattr(analysis, 'confidence', 0.0):.0%}" if analysis else "",
                }
            )
    return rows


async def run_graph(pr_url: str, thread_id: str, resume_value=None):
    """Invoke the graph once. Returns the final result or {'__interrupt__': ...}."""
    async with AsyncSqliteSaver.from_conn_string(db_path()) as cp:
        await cp.setup()
        graph = build_graph(cp, require_escalation_confirmation=True)
        cfg = {"configurable": {"thread_id": thread_id}}
        if resume_value is None:
            return await graph.ainvoke({"pr_url": pr_url, "thread_id": thread_id}, cfg)
        return await graph.ainvoke(Command(resume=resume_value), cfg)


def set_loaded_session(thread_id: str, pr_url: str) -> None:
    st.session_state.thread_id = thread_id
    st.session_state.pr_url = pr_url
    st.session_state.interrupt_payload = None
    st.session_state.final = None
    st.session_state.last_error = None


# ─── Sidebar — recent sessions / calibration / time-travel ─────────────────
with st.sidebar:
    st.header("Recent sessions")
    try:
        rows = run_async(recent_threads(limit=10))
    except Exception as exc:  # noqa: BLE001
        rows = []
        st.caption(f"No audit database yet: {exc}")

    if not rows:
        st.caption("No sessions yet. Run a review to populate audit_events.")
    else:
        for r in rows:
            label = (
                f"{str(r['thread_id'])[:8]} · {r['worst_risk']} · "
                f"{r.get('last_action') or '-'}:{r.get('last_decision') or '-'}"
            )
            if st.button(label, key=f"load_{r['thread_id']}", help=str(r["pr_url"])):
                set_loaded_session(str(r["thread_id"]), str(r["pr_url"]))
                st.rerun()

    with st.expander("Calibration bonus"):
        try:
            cal = run_async(calibration_rows())
            st.dataframe(cal, hide_index=True, use_container_width=True)
        except Exception as exc:  # noqa: BLE001
            st.caption(f"Calibration unavailable: {exc}")

    if st.session_state.thread_id:
        with st.expander("Time-travel checkpoints"):
            st.caption("Use the CLI helper to fork/resume from a checkpoint with a different answer.")
            st.code(
                f"uv run python -m bonus.time_travel --thread {st.session_state.thread_id} --list",
                language="bash",
            )
            if st.button("Load checkpoint list"):
                try:
                    checkpoints = run_async(load_checkpoints(st.session_state.thread_id))
                    st.dataframe(checkpoints, hide_index=True, use_container_width=True)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Could not load checkpoints: {exc}")


# ─── Top form — start a new review ─────────────────────────────────────────
with st.form("start"):
    pr_url = st.text_input(
        "PR URL",
        value=st.session_state.pr_url,
        placeholder="https://github.com/VinUni-AI20k/PR-Demo/pull/1",
    )
    submitted = st.form_submit_button("Run review", type="primary")


# ─── Renderers per interrupt kind ──────────────────────────────────────────
def render_approval_card(payload: dict) -> dict | None:
    """58–72% bucket/final confirm: show the LLM review + 3 buttons."""
    conf = payload["confidence"]
    stage = payload.get("stage", "initial_review")
    title = "Final confirmation after escalation" if stage == "refined_after_escalation" else "Approval requested"
    st.subheader(f"{title} — confidence {conf:.0%}")
    st.caption(payload["confidence_reasoning"])
    st.markdown(payload["summary"])

    if payload.get("risk_factors"):
        st.warning("\n".join(f"- {risk}" for risk in payload["risk_factors"]))

    comments = payload.get("comments", [])
    if comments:
        st.markdown("**Proposed review comments**")
        for c in comments:
            st.markdown(f"- **[{c['severity']}]** `{c['file']}:{c.get('line') or '?'}` — {c['body']}")
    else:
        st.info("No line-level comments were generated.")

    with st.expander("Diff preview"):
        st.code(payload.get("diff_preview", ""), language="diff")

    feedback = st.text_area(
        "Feedback / edit instructions (optional)",
        key=f"approval_feedback_{stage}",
        placeholder="For Edit, tell the agent exactly how to rewrite the review before posting.",
    )
    col1, col2, col3 = st.columns(3)
    if col1.button("Approve", type="primary", key=f"approve_{stage}"):
        return {"choice": "approve", "feedback": feedback}
    if col2.button("Reject", key=f"reject_{stage}"):
        return {"choice": "reject", "feedback": feedback}
    if col3.button("Edit then post", key=f"edit_{stage}"):
        if not feedback.strip():
            st.warning("Add edit instructions before choosing Edit.")
            return None
        return {"choice": "edit", "feedback": feedback}
    return None


def render_escalation_card(payload: dict) -> dict | None:
    """<58% bucket: show risk factors + question form."""
    conf = payload["confidence"]
    st.subheader(f"Strong escalation — confidence {conf:.0%}")
    st.caption(payload["confidence_reasoning"])
    if payload.get("risk_factors"):
        st.error("\n".join(f"- {risk}" for risk in payload["risk_factors"]))
    st.markdown(payload["summary"])

    with st.expander("Diff preview"):
        st.code(payload.get("diff_preview", ""), language="diff")

    with st.form("escalation"):
        answers: dict[str, str] = {}
        for idx, question in enumerate(payload.get("questions", []), start=1):
            answers[question] = st.text_area(f"Q{idx}. {question}", key=f"escalation_q_{idx}")
        submitted_answers = st.form_submit_button("Submit answers", type="primary")
        if submitted_answers:
            if not any(ans.strip() for ans in answers.values()):
                st.warning("Provide at least one answer so the agent can synthesize a better review.")
                return None
            return answers
    return None


# ─── Main flow ─────────────────────────────────────────────────────────────
if submitted and pr_url:
    st.session_state.pr_url = pr_url.strip()
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.interrupt_payload = None
    st.session_state.final = None
    st.session_state.last_error = None

    try:
        with st.spinner("Fetching PR + asking the LLM..."):
            result = run_async(run_graph(st.session_state.pr_url, st.session_state.thread_id))
        if "__interrupt__" in result:
            st.session_state.interrupt_payload = result["__interrupt__"][0].value
        else:
            st.session_state.final = result
    except Exception as exc:  # noqa: BLE001
        st.session_state.last_error = exc


if st.session_state.last_error is not None:
    st.error("The graph run failed. Check .env credentials and the PR URL.")
    st.exception(st.session_state.last_error)


# Render the current interrupt card, if any
payload = st.session_state.interrupt_payload
if payload is not None:
    kind = payload["kind"]
    if kind == "approval_request":
        answer = render_approval_card(payload)
    elif kind == "escalation":
        answer = render_escalation_card(payload)
    else:
        st.error(f"Unknown interrupt kind: {kind}")
        answer = None

    if answer is not None:
        try:
            with st.spinner("Resuming graph..."):
                result = run_async(
                    run_graph(
                        st.session_state.pr_url,
                        st.session_state.thread_id,
                        resume_value=answer,
                    )
                )
            if "__interrupt__" in result:
                st.session_state.interrupt_payload = result["__interrupt__"][0].value
            else:
                st.session_state.interrupt_payload = None
                st.session_state.final = result
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.session_state.last_error = exc
            st.rerun()


# Render final state, if reached
if st.session_state.final is not None:
    final = st.session_state.final
    action = final.get("final_action", "?")
    if action.startswith("auto") or action.startswith("committed"):
        st.success(f"✓ {action} — review flow completed")
        st.link_button("Open PR on GitHub", st.session_state.pr_url)
    elif action == "rejected":
        st.warning("Rejected — no comment posted")
    else:
        st.info(f"final_action = {action}")

    if final.get("posted_comment_body"):
        with st.expander("Posted / generated comment body"):
            st.markdown(final["posted_comment_body"])

    st.caption(
        f"thread_id = {st.session_state.thread_id}  ·  replay: "
        f"`uv run python -m audit.replay --thread {st.session_state.thread_id}`"
    )

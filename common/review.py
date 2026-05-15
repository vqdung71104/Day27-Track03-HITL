"""Shared review logic for the HITL PR-review exercises and Streamlit app.

The exercises intentionally keep the LangGraph control flow visible, while this
module centralizes the prompt, confidence calibration, Markdown rendering, and
bonus auto-edit / re-synthesis helpers so every entry point behaves the same.
"""

from __future__ import annotations

import os
import re
from typing import Any

from common.schemas import (
    AUTO_APPROVE_THRESHOLD,
    ESCALATE_THRESHOLD,
    PRAnalysis,
    ReviewComment,
    ReviewState,
)

MAX_DIFF_CHARS = 14_000

REVIEW_SYSTEM_PROMPT = f"""You are a senior software engineer reviewing a GitHub pull request.
Return ONLY the requested structured schema.

Confidence definition:
- confidence is the probability that your review is complete enough to act on.
- Use confidence >= {AUTO_APPROVE_THRESHOLD:.2f} only for tiny, mechanical, low-risk changes.
- Use {ESCALATE_THRESHOLD:.2f} <= confidence < {AUTO_APPROVE_THRESHOLD:.2f} when the review is useful but a human should confirm context.
- Use confidence < {ESCALATE_THRESHOLD:.2f} for auth, security, data loss, migrations, SQL, secrets, plaintext tokens/passwords, hard-coded identities, missing tests, or unclear production behavior.

Review requirements:
- Mention concrete files and line numbers when possible.
- Prefer actionable comments over vague advice.
- Put security/data-integrity concerns in risk_factors.
- If confidence < {ESCALATE_THRESHOLD:.2f}, populate escalation_questions with 2-4 specific, context-rich questions that reference the changed files/sections.
- Never auto-approve changes involving authentication, password/token handling, SQL construction, data migrations, or production sync behavior.
"""

REFINE_SYSTEM_PROMPT = f"""You are refining a PR review after a human answered escalation questions.
Return ONLY the requested structured schema.
Use the answers to reduce uncertainty, but keep confidence below {AUTO_APPROVE_THRESHOLD:.2f} if material security or data-integrity risks remain.
Include any remaining blockers or follow-up questions in comments/risk_factors.
"""

AUTO_EDIT_SYSTEM_PROMPT = """You rewrite an automated PR review using a human reviewer's edit instructions.
Return ONLY the requested structured schema. Preserve technically important findings,
apply the human's requested tone/content changes, and do not invent files that are not in the diff.
"""


def truncate_diff(diff: str, limit: int = MAX_DIFF_CHARS) -> str:
    """Keep prompts/UI responsive while preserving the beginning and end of a diff."""
    if len(diff) <= limit:
        return diff
    head = diff[: limit // 2]
    tail = diff[-limit // 2 :]
    return f"{head}\n\n... [diff truncated: {len(diff) - limit} characters omitted] ...\n\n{tail}"


def _files_text(files: list[str] | None) -> str:
    return ", ".join(files or []) or "unknown"


def initial_review_messages(*, title: str, diff: str, files: list[str] | None = None) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": REVIEW_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"PR title: {title}\n"
                f"Files changed: {_files_text(files)}\n\n"
                f"Unified diff:\n{truncate_diff(diff)}"
            ),
        },
    ]


def _analysis_json(a: PRAnalysis) -> str:
    return a.model_dump_json(indent=2)


def refine_review_messages(state: ReviewState) -> list[dict[str, str]]:
    qa = "\n".join(
        f"Q: {q}\nA: {answer}" for q, answer in (state.get("escalation_answers") or {}).items()
    )
    return [
        {"role": "system", "content": REFINE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"PR title: {state.get('pr_title', '')}\n"
                f"Files changed: {_files_text(state.get('pr_files'))}\n\n"
                f"Original structured analysis:\n{_analysis_json(state['analysis'])}\n\n"
                f"Reviewer Q&A:\n{qa or '(no answers provided)'}\n\n"
                f"Unified diff:\n{truncate_diff(state['pr_diff'])}"
            ),
        },
    ]


def auto_edit_messages(state: ReviewState) -> list[dict[str, str]]:
    feedback = state.get("human_feedback") or "No extra edit instructions were provided."
    return [
        {"role": "system", "content": AUTO_EDIT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Human edit instructions:\n{feedback}\n\n"
                f"Current structured analysis:\n{_analysis_json(state['analysis'])}\n\n"
                f"PR title: {state.get('pr_title', '')}\n"
                f"Files changed: {_files_text(state.get('pr_files'))}\n\n"
                f"Unified diff:\n{truncate_diff(state['pr_diff'])}"
            ),
        },
    ]


def _append_unique(items: list[str], *candidates: str) -> list[str]:
    seen = {item.strip().lower() for item in items if item.strip()}
    out = [item for item in items if item.strip()]
    for cand in candidates:
        key = cand.strip().lower()
        if key and key not in seen:
            out.append(cand)
            seen.add(key)
    return out


def _has_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(p, text, flags=re.IGNORECASE | re.MULTILINE) for p in patterns)


def _contains_schema_or_migration_risk(text: str) -> bool:
    return _has_any(
        text,
        [
            r"\bmigration\b",
            r"\bschema\b",
            r"\bALTER\s+TABLE\b",
            r"\bCREATE\s+TABLE\b",
            r"\badd\s+column\b",
            r"\bdefault\b.*\bnull\b",
            r"priority",
        ],
    )


def _contains_security_risk(text: str) -> bool:
    return _has_any(
        text,
        [
            r"\bmd5\b",
            r"hashlib\.md5",
            r"password",
            r"passwd",
            r"\btoken\b",
            r"secret",
            r"api[_-]?key",
            r"auth",
            r"login",
            r"jwt",
            r"bearer",
            r"\bsql\b",
            r"SELECT\s+.*\+",
            r"INSERT\s+.*\+",
            r"UPDATE\s+.*\+",
            r"DELETE\s+.*\+",
            r"execute\([^)]*\+",
            r"user_id\s*=\s*[\"']?1[\"']?",
            r"http://",
            r"sync",
            r"plaintext",
            r"plain[- ]?text",
        ],
    )


def _synthetic_comments_for_security(diff: str) -> list[ReviewComment]:
    comments: list[ReviewComment] = []
    lower = diff.lower()
    if "md5" in lower or "password" in lower:
        comments.append(
            ReviewComment(
                file="changed file",
                line=None,
                severity="blocker",
                body="Password handling appears security-sensitive; avoid MD5/plaintext storage and use a slow salted password hashing scheme plus tests.",
            )
        )
    if "execute(" in lower or "sql" in lower:
        comments.append(
            ReviewComment(
                file="changed file",
                line=None,
                severity="blocker",
                body="SQL construction appears risky; use parameterized queries and add tests for malicious input.",
            )
        )
    if "token" in lower or "http://" in lower or "sync" in lower:
        comments.append(
            ReviewComment(
                file="changed file",
                line=None,
                severity="issue",
                body="Cloud sync/token handling needs production context: enforce HTTPS, avoid storing plaintext secrets, and document retry/error behavior.",
            )
        )
    return comments


def calibrate_analysis(a: PRAnalysis, *, diff: str, title: str = "", files: list[str] | None = None) -> PRAnalysis:
    """Apply deterministic safety calibration on top of the LLM's self score.

    LLM self-confidence can be too optimistic on security/auth/data changes. The
    assignment's routing depends on risk, so this guardrail caps confidence into
    the correct bucket when high-risk patterns are present and ensures escalation
    questions exist.
    """
    combined = "\n".join([title, "\n".join(files or []), diff])
    confidence = float(a.confidence)
    risk_factors = list(a.risk_factors)
    questions = list(a.escalation_questions)
    comments = list(a.comments)
    reasoning = a.confidence_reasoning

    if _contains_security_risk(combined):
        confidence = min(confidence, ESCALATE_THRESHOLD - 0.06)
        risk_factors = _append_unique(
            risk_factors,
            "Security-sensitive authentication/password/token or SQL/sync behavior detected in the diff.",
            "Human context is required before posting or approving this review.",
        )
        questions = _append_unique(
            questions,
            "Which files/paths introduce authentication, password/token handling, SQL construction, or cloud sync, and are they intended for production use?",
            "Should passwords/tokens be stored or transmitted here, and what hashing/encryption/HTTPS guarantees are required?",
            "Are there tests covering malicious input, failed sync, and authorization boundaries for this change?",
        )
        if not comments:
            comments = _synthetic_comments_for_security(diff)
        reasoning = (
            reasoning
            + " Safety calibration capped confidence because the diff appears to touch security/auth/data-sync or SQL-sensitive behavior."
        )
    elif _contains_schema_or_migration_risk(combined):
        confidence = min(max(confidence, ESCALATE_THRESHOLD + 0.04), AUTO_APPROVE_THRESHOLD - 0.03)
        risk_factors = _append_unique(
            risk_factors,
            "Schema/data-model behavior may need a migration/backward-compatibility check.",
        )
        questions = _append_unique(
            questions,
            "Is a migration or backward-compatibility plan required for the schema/data-model change?",
        )
        reasoning = (
            reasoning
            + " Safety calibration routed this schema-like change through human approval instead of auto-approval."
        )
    else:
        confidence = max(0.0, min(1.0, confidence))

    # Pydantic has already validated the original model; create a new validated copy.
    return a.model_copy(
        update={
            "confidence": max(0.0, min(1.0, confidence)),
            "risk_factors": risk_factors,
            "comments": comments,
            "confidence_reasoning": reasoning.strip(),
            "escalation_questions": questions,
        }
    )


def fake_analysis(*, title: str, diff: str, files: list[str] | None = None) -> PRAnalysis:
    """Deterministic local mode for smoke tests: set HITL_FAKE_LLM=1."""
    combined = "\n".join([title, "\n".join(files or []), diff])
    if _contains_security_risk(combined):
        return PRAnalysis(
            summary="This PR touches security-sensitive login/sync/storage behavior and needs a careful human review before a comment is posted.",
            risk_factors=[
                "Authentication, password/token handling, SQL, or sync-related code was detected.",
                "The change may need security review and targeted tests.",
            ],
            comments=_synthetic_comments_for_security(diff),
            confidence=0.46,
            confidence_reasoning="Local fake analysis detected high-risk security/data patterns, so confidence is intentionally low.",
            escalation_questions=[
                "What production security guarantees are required for the authentication/token/sync paths changed by this PR?",
                "Are passwords or tokens ever stored/transmitted, and should they be encrypted or hashed with a stronger scheme?",
                "Which tests cover malicious input, failed sync, and authorization boundaries?",
            ],
        )
    if _contains_schema_or_migration_risk(combined):
        return PRAnalysis(
            summary="This PR appears to make a small schema/data-model change that is likely reasonable but should be confirmed for migration/backward compatibility.",
            risk_factors=["Potential schema or migration compatibility question."],
            comments=[
                ReviewComment(
                    file=(files or ["changed file"])[0],
                    line=None,
                    severity="suggestion",
                    body="Confirm whether existing data needs a migration/default value and add a small regression test for the new field.",
                )
            ],
            confidence=0.66,
            confidence_reasoning="Local fake analysis found a schema-like change, so it routes to human approval.",
            escalation_questions=["Is a migration/default/backward-compatibility plan required for this schema change?"],
        )
    return PRAnalysis(
        summary="This looks like a small low-risk PR with no obvious security or data-integrity concerns.",
        risk_factors=[],
        comments=[
            ReviewComment(
                file=(files or ["changed file"])[0],
                line=None,
                severity="nit",
                body="No blocking issues found; consider adding/keeping focused tests if behavior changed.",
            )
        ],
        confidence=0.82,
        confidence_reasoning="Local fake analysis found only low-risk patterns.",
        escalation_questions=[],
    )


def _use_fake_llm() -> bool:
    return os.environ.get("HITL_FAKE_LLM", "").strip().lower() in {"1", "true", "yes", "on"}


def analyze_pr_sync(state: ReviewState) -> PRAnalysis:
    if _use_fake_llm():
        return calibrate_analysis(
            fake_analysis(title=state.get("pr_title", ""), diff=state["pr_diff"], files=state.get("pr_files")),
            diff=state["pr_diff"],
            title=state.get("pr_title", ""),
            files=state.get("pr_files"),
        )
    from common.llm import get_llm

    llm = get_llm().with_structured_output(PRAnalysis)
    a: PRAnalysis = llm.invoke(
        initial_review_messages(
            title=state.get("pr_title", ""), diff=state["pr_diff"], files=state.get("pr_files")
        )
    )
    return calibrate_analysis(a, diff=state["pr_diff"], title=state.get("pr_title", ""), files=state.get("pr_files"))


async def analyze_pr_async(state: ReviewState) -> PRAnalysis:
    if _use_fake_llm():
        return analyze_pr_sync(state)
    from common.llm import get_llm

    llm = get_llm().with_structured_output(PRAnalysis)
    a: PRAnalysis = await llm.ainvoke(
        initial_review_messages(
            title=state.get("pr_title", ""), diff=state["pr_diff"], files=state.get("pr_files")
        )
    )
    return calibrate_analysis(a, diff=state["pr_diff"], title=state.get("pr_title", ""), files=state.get("pr_files"))


def synthesize_review_sync(state: ReviewState) -> PRAnalysis:
    if _use_fake_llm():
        old = state["analysis"]
        return old.model_copy(
            update={
                "summary": old.summary + " Reviewer escalation answers were incorporated into this refined review.",
                "confidence": min(0.86, max(old.confidence + 0.20, ESCALATE_THRESHOLD + 0.10)),
                "confidence_reasoning": old.confidence_reasoning
                + " Confidence increased after incorporating reviewer answers, but remaining risks are still documented.",
            }
        )
    from common.llm import get_llm

    llm = get_llm().with_structured_output(PRAnalysis)
    refined: PRAnalysis = llm.invoke(refine_review_messages(state))
    return calibrate_analysis(refined, diff=state["pr_diff"], title=state.get("pr_title", ""), files=state.get("pr_files"))


async def synthesize_review_async(state: ReviewState) -> PRAnalysis:
    if _use_fake_llm():
        return synthesize_review_sync(state)
    from common.llm import get_llm

    llm = get_llm().with_structured_output(PRAnalysis)
    refined: PRAnalysis = await llm.ainvoke(refine_review_messages(state))
    return calibrate_analysis(refined, diff=state["pr_diff"], title=state.get("pr_title", ""), files=state.get("pr_files"))


def auto_edit_review_sync(state: ReviewState) -> PRAnalysis:
    if _use_fake_llm():
        old = state["analysis"]
        feedback = state.get("human_feedback") or "human edits"
        return old.model_copy(
            update={
                "summary": old.summary + f" Edited per reviewer feedback: {feedback}",
                "confidence_reasoning": old.confidence_reasoning + " The review text was rewritten according to human edit feedback.",
            }
        )
    from common.llm import get_llm

    llm = get_llm().with_structured_output(PRAnalysis)
    edited: PRAnalysis = llm.invoke(auto_edit_messages(state))
    return calibrate_analysis(edited, diff=state["pr_diff"], title=state.get("pr_title", ""), files=state.get("pr_files"))


async def auto_edit_review_async(state: ReviewState) -> PRAnalysis:
    if _use_fake_llm():
        return auto_edit_review_sync(state)
    from common.llm import get_llm

    llm = get_llm().with_structured_output(PRAnalysis)
    edited: PRAnalysis = await llm.ainvoke(auto_edit_messages(state))
    return calibrate_analysis(edited, diff=state["pr_diff"], title=state.get("pr_title", ""), files=state.get("pr_files"))


def render_comment_body(state: ReviewState) -> str:
    """Build the Markdown comment body posted back to the PR."""
    a = state["analysis"]
    lines = [f"### Automated HITL review (confidence {a.confidence:.0%})", "", a.summary, ""]
    if a.risk_factors:
        lines.append("**Risk factors**")
        for risk in a.risk_factors:
            lines.append(f"- {risk}")
        lines.append("")
    if a.comments:
        lines.append("**Review comments**")
        for c in a.comments:
            lines.append(f"- **[{c.severity}]** `{c.file}:{c.line or '?'}` — {c.body}")
    else:
        lines.append("No specific line comments were generated.")
    if state.get("human_feedback"):
        lines.append(f"\n_Reviewer note: {state['human_feedback']}_")
    if state.get("escalation_answers"):
        lines.append("\n_Reviewer answered escalation questions:_")
        for q, ans in state["escalation_answers"].items():
            lines.append(f"> **{q}** {ans}")
    lines.append("\n---\n_Generated by the Day27 HITL PR Review Agent._")
    return "\n".join(lines)


def summarize_answers(answers: dict[str, str] | None, limit: int = 500) -> str:
    if not answers:
        return "No answers supplied."
    text = "; ".join(f"{q} => {a}" for q, a in answers.items())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def normalize_human_response(resp: Any) -> dict[str, str]:
    """Defensive parsing for CLI/Streamlit Command(resume=...) values."""
    if not isinstance(resp, dict):
        return {"choice": "reject", "feedback": f"Invalid response: {resp!r}"}
    choice = str(resp.get("choice", "reject")).strip().lower()
    if choice not in {"approve", "reject", "edit"}:
        choice = "reject"
    return {"choice": choice, "feedback": str(resp.get("feedback") or "")}

"""Presentation state lives with the assistant message, never in the query card.

Only role/content go to the model. The UI locale, current answer policy and
bounded server-generated descriptors travel separately. Old SQLite history
without descriptors stays readable after either an upgrade or rollback.
"""

import re
from typing import Literal

from langchain_core.messages import convert_to_openai_messages, trim_messages
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic_core import PydanticUseDefault

INTENTS = ("chat", "scope_answer", "system_meta", "revise_reply")
MAX_TEXT = 6000


class Presentation(BaseModel):
    model_config = ConfigDict(strict=True)
    format: Literal["auto", "numbered", "bullets", "paragraph", "table"] = "auto"
    topic: Literal[
        "auto",
        "language",
        "feedback",
        "identity",
        "architecture",
        "capabilities",
        "coverage",
    ] = "auto"
    item_limit: int | None = Field(default=None, ge=1, le=12)
    focus_tools: list[str] = Field(default_factory=list, max_length=16)
    # Old plans did not distinguish a menu from a formatted explanation.
    list_requested: bool | None = Field(default=None, exclude_if=lambda value: value is None)

    @field_validator("format", mode="before")
    @classmethod
    def normalise_style(cls, value):
        if not isinstance(value, str):
            return value
        aliases = {
            "bullet": "bullets",
            "bullet_list": "bullets",
            "unordered": "bullets",
            "unordered_list": "bullets",
            "ordered": "numbered",
            "numbered_list": "numbered",
            "ordered_list": "numbered",
        }
        token = value.strip().lower().replace("-", "_").replace(" ", "_")
        return aliases.get(token, token)

    @field_validator("*", mode="wrap")
    @classmethod
    def optional_hints(cls, value, handler):
        # A cosmetic hint never grants an action. Discard only the bad hint,
        # keeping the separate, strict tool and parameter contracts intact.
        try:
            return handler(value)
        except ValidationError:
            raise PydanticUseDefault from None


def resolve_format(plan):
    """A concrete layout in the draft is useful even when format was omitted."""
    style = plan.get("format", "auto")
    if style != "auto":
        return style
    draft = plan.get("response") or ""
    for fmt, rx in (
        ("bullets", r"^\s*[-•*·]\s*\S"),
        ("numbered", r"^\s*\d+[.)、]\s*\S"),
        ("table", r"^\s*\|.+\|"),
    ):
        if len(re.findall(rx, draft, re.MULTILINE)) >= 2:
            return fmt
    return style


def history_messages(history):
    """Use LangChain's complete-turn trimming and strip any local annotations."""
    clean = [
        {"role": m["role"], "content": m["content"][:MAX_TEXT]}
        for m in (history or [])[-12:]
        if isinstance(m, dict)
        and m.get("role") in ("user", "assistant")
        and isinstance(m.get("content"), str)
        and m["content"].strip()
    ]
    if not clean:
        return []
    recent = trim_messages(
        clean,
        max_tokens=12000,
        token_counter=lambda ms: sum(len(m.content) for m in ms),
        strategy="last",
        start_on="human",
        end_on="ai",
        allow_partial=False,
    )
    return convert_to_openai_messages(recent)


def descriptor(out):
    r, t = out.get("result") or {}, out.get("trace") or {}
    plan = t.get("intent_plan") or {}
    kind = r.get("kind") or out.get("tool") or "unknown"
    return {
        "kind": kind,
        **({"sample": r["sample"]} if kind == "field_sample" and r.get("sample") else {}),
        "lang": t.get("lang", "zh"),
        "format": r.get("format") or plan.get("format") or "auto",
        "topic": plan.get("topic") or (r.get("field") if kind == "information" else None) or "auto",
        "truncated": len(out.get("answer") or "") > MAX_TEXT,
        "listed_tools": r.get("listed_tools", []),
        **{k: r[k] for k in ("list_requested", "focus_tools") if k in r},
        "substantive": kind not in ("model_unavailable", "intent_clarify")
        and not (kind == "dataset_scope" and t.get("composition") == "fallback")
        and (
            kind not in ("system_runtime", "conversation")
            or plan.get("topic") in ("architecture", "language", "identity", "coverage")
        )
        and not r.get("needs_user")
        and out.get("planner_status", t.get("planner_status")) != "failed"
        and t.get("composition") not in ("unsupported_input","unavailable")
        and not (t.get("writer_errors") and t.get("composition")=="verified_fallback"),
    }


def previous(history):
    """Nearest reply plus nearest substantial answer for a correction after small talk."""
    latest = {}
    for i in range(len(history) - 1, 0, -1):
        a, u = history[i], history[i - 1]
        if a.get("role") != "assistant" or u.get("role") != "user":
            continue
        meta = a.get("presentation") or {}
        turn = {
            **meta,
            "question": u.get("content", ""),
            "answer": a.get("content", ""),
        }
        if not latest:
            latest = turn
        if meta.get("substantive"):
            if turn is not latest:
                latest["anchor"] = turn
            break
    return latest


def planner_context(state):
    """Only server-owned flags. Never elevate user or model prose to system instructions."""
    last = state.get("previous_reply") or {}
    from engine.road_request import address_book
    checkpoint = state.get("last") or {}
    data = (checkpoint.get("snapshots") or [{}])[-1]

    def describe(reply):
        return {
            k: reply[k]
            for k in ("kind", "lang", "topic", "format", "truncated",
                      "list_requested", "listed_tools", "focus_tools")
            if k in reply
        }

    return {
        "answer_lang": state.get("lang") or "zh",
        "ui_lang": state.get("ui_lang") or "zh",
        "lang_source": state.get("lang_source") or "question",
        "lang_mode": state.get("lang_mode") or "auto",
        "last_reply": describe(last),
        "last_language_matched": last.get("lang") == state.get("lang")
        if last.get("lang")
        else None,
        "last_substantive": describe(last.get("anchor") or last),
        "road_week": (checkpoint.get("result") or {}).get("road_context"),
        "road_unresolved": bool(checkpoint.get("road_unresolved")),
        "paired_observations": address_book(checkpoint.get("result")) if checkpoint.get("tool")=="weekly_diagnosis" else [],
        "suspended_road": ((checkpoint.get("suspended_road") or {}).get("result") or {}).get("road_context"),
        "consultation": checkpoint.get("consultation"),
        "active_metric": (data.get("scope") or {}).get("metric"),
        "active_scope": state.get("observation") or {k:v for k,v in (data.get("scope") or {}).items()
                         if k in ("day","hours","group","sensor","metric") and v is not None},
        "input_scope": state["scope"].model_dump(
            mode="json", exclude_defaults=True,
            include={"start","end","hours","sensor","sensors","weekdays","issue"}
        ) if state.get("scope") else {},
    }

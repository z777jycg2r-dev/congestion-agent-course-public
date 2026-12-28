"""The dispatch decision for one planner attempt, including failed attempts."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

from engine import intent_planner, reply_state


Route = Literal[
    "repair_plan", "execute", "read_result", "execute_task", "conversation",
    "present", "structured_turn", "road_decision", "sample_evidence", "forecast",
]
ROUTES = get_args(Route)
_INTENTS = (*intent_planner.INTENT_TYPES, "view_goal", "field_sample", "structured_turn", "road_week",
            "navigate", "missing_speed_slot", "map_ranked_date", "export_help")
_TOOLS = (*intent_planner.TOOL_PARAMS, "analyze_result", "observed_speed")


def labels(plan: dict | None, prefix: str) -> dict[str, str]:
    """Keep unknown model strings, arguments and reply drafts out of events."""
    plan = plan or {}
    return {
        f"{prefix}_{key}": value
        for key, value, allowed in (
            ("intent", plan.get("intent_type"), _INTENTS),
            ("tool", plan.get("tool"), _TOOLS),
        )
        if isinstance(value, str) and value in allowed
    }


@dataclass(frozen=True)
class IntentDecision:
    """Snapshot the validation result independently of mutable graph channels."""

    route: Route
    reasons: tuple[str, ...]
    proposal: dict[str, Any] = field(repr=False)
    validated: dict[str, Any] | None = field(repr=False)
    error: dict[str, Any] | None = field(repr=False)

    @property
    def intent(self) -> str | None:
        return (self.validated or {}).get("intent_type")

    @property
    def tool(self) -> str | None:
        return (self.validated or {}).get("tool")

    def trace(self) -> dict[str, Any]:
        return {
            **labels(self.proposal, "proposed"),
            **labels(self.validated, "accepted"),
            "route": self.route,
            "reasons": list(self.reasons),
        }


def _route(result: dict, attempts: int) -> Route:
    """Use only this attempt's bindings. Earlier graph channels may be stale."""
    error = result.get("error")
    if error:
        if attempts < 2 and error.get("code") not in ("planner_unavailable", "low_confidence", "needs_user"):
            return "repair_plan"
        return "execute"
    if result.get("output"):
        return "present"
    intent = (result.get("validated") or {}).get("intent_type")
    if intent == "query_tool" and result["validated"].get("tool") == "predict_traffic":
        return "forecast"
    if intent == "field_sample":
        return "sample_evidence"
    if intent == "road_week":
        return "road_decision"
    if result.get("turn"):
        return "structured_turn"
    if result.get("jobs"):
        return "execute_task"
    if result.get("messages"):
        return "read_result"
    if intent in reply_state.INTENTS:
        return "conversation"
    return "execute"


def decide(proposal: dict, result: dict, attempts: int, reasons: list[str]) -> IntentDecision:
    route = _route(result, attempts)
    error = result.get("error")
    accepted = None if error else result.get("validated")
    if error:
        reasons.append("repair_required" if route == "repair_plan" else
                       "planner_unavailable" if error.get("code") == "planner_unavailable"
                       else "validation_failed")
    elif route == "read_result" and proposal.get("tool") != "analyze_result":
        reasons.append("bound_result_read")
    elif accepted and not reasons:
        if accepted.get("intent_type") != proposal.get("intent_type"):
            reasons.append("intent_normalized")
        elif accepted.get("tool") != proposal.get("tool"):
            reasons.append("tool_normalized")
        elif (accepted.get("params") or {}) != (proposal.get("params") or {}):
            reasons.append("parameters_normalized")
    return IntentDecision(route, tuple(dict.fromkeys(reasons)), deepcopy(proposal),
                          deepcopy(accepted), deepcopy(error))

"""One commit boundary between language planning and capability execution.

The graph writes a single TurnFrame and chooses its successor atomically. Graph
channels carrying a proposal are never inputs to a running executor. Legacy
dictionary adapters get fresh copies of accepted inputs, not write access to
the snapshot. Working values such as tool results are outside the snapshot.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from engine.intent_decision import IntentDecision
from engine.task_control import BoundTask
from engine.view_goal import Selection


@dataclass(frozen=True)
class Checkpoint:
    revision: int
    result: str | None
    active: str | None
    visible: str | None
    road: str | None

    @classmethod
    def at(cls, state):
        last = state.get("last") or {}
        parent = last.get("result") or {}
        return cls(state.get("revision",0), last.get("result_id"), last.get("active_result_id"),
                   last.get("displayed_result_id"), parent.get("road_revision"))


@dataclass(frozen=True)
class TurnFrame:
    checkpoint: Checkpoint
    task: BoundTask
    _decision: IntentDecision = field(repr=False)
    _turn: Any = field(repr=False)
    _jobs: tuple = field(repr=False)
    _grant: str | Selection | None = field(repr=False)
    _read: tuple = field(repr=False)

    @classmethod
    def commit(cls, state, result):
        decision = deepcopy(result["decision"])
        checkpoint = Checkpoint.at(state)
        turn = result.get("turn") if decision.route=="structured_turn" else None
        jobs = result.get("jobs") if decision.route=="execute_task" else ()
        read = result.get("messages") if decision.route=="read_result" else ()
        accepted = not decision.error and decision.validated is not None
        grant = result.get("confirmed_action") if accepted else None
        # A decision has exactly one lowering. An injected binding cannot
        # supersede it, even at the same checkpoint and on the same route.
        task = BoundTask.bind(decision, checkpoint.revision, turn)
        if "bound_task" in result and result["bound_task"] != task:
            raise RuntimeError("task is not bound to this decision")
        return cls(checkpoint, task, decision, deepcopy(turn), tuple(deepcopy(jobs or ())), grant,
                   tuple(deepcopy(read or ())))

    def inputs(self, state, step):
        """Project a detached view for this capability and its terminal guards."""
        if Checkpoint.at(state) != self.checkpoint:
            raise RuntimeError("execution checkpoint has changed")
        route = self.task.route
        if step != route and step not in ("present", "publish"):
            continuation = ((route=="execute_task" and step in ("verify_task", "merge_results"))
                            or (route=="execute" and step=="read_result")
                            or (step=="repair_plan" and route=="execute_task" and state.get("error")))
            if not continuation:
                raise RuntimeError("executor conflicts with committed route")
        decision = deepcopy(self._decision)
        context = dict(state, decision=decision, bound_task=self.task,
                       validated=deepcopy(decision.validated), plan=deepcopy(decision.validated or {}),
                       confirmed_action=self._grant, jobs=list(deepcopy(self._jobs)), turn=deepcopy(self._turn))
        if step=="read_result" and route=="read_result":
            context["messages"] = list(deepcopy(self._read))
        return context

    def trace(self):
        return dict(self.task.trace(), parent_revision=self.checkpoint.road,
                    has_active=bool(self.checkpoint.active or self.checkpoint.result), has_visible=bool(self.checkpoint.visible),
                    jobs=len(self._jobs), explicit_grant=self._grant is not None)


def invoke(state, step, operation):
    frame = state.get("frame")
    if frame is not None and step not in ("load_context", "model_plan", "validate"):
        state = frame.inputs(state, step)
    return operation(state)


def commit_update(state, result):
    frame = TurnFrame.commit(state, result)
    # Clear stale channels on every repair. Payloads exist only inside the
    # committed frame. Tool messages after execution are results, not plans.
    values = {k:v for k,v in result.items() if k not in
              {"turn", "decision","validated","bound_task","jobs","confirmed_action"}}
    values.update(frame=frame, plan={})
    if frame.task.route != "read_result":
        values["messages"] = []
    return values


def replays_card(turn):
    """A zero-argument action can only express an unchanged, whole card.

    Require all selection operands to go through row binding. Day and sensor
    on the UI request itself are equality constraints checked before release.
    """
    data = turn.model_dump(mode="json", exclude_defaults=True)
    return (data.get("op") == "ui" and not set(data) - {"op", "ui"}
            and not set(data.get("ui", {})) - {"target", "mode", "day", "sensor"})

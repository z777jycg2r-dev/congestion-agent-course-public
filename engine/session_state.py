"""One conversation revision. Only an isolated turn draft may be edited.

The analytical checkpoint retains its legacy wire format. Display handles and
reply context are projections, so neither can drift from its source on reload.
"""

from copy import deepcopy
from dataclasses import dataclass, field
from time import time

SCHEMA_VERSION = 1
HISTORY_LIMIT = 12


@dataclass
class SessionState:
    revision: int = 0
    last: dict = field(default_factory=dict)
    focus: list = field(default_factory=list)
    history: list = field(default_factory=list)

    @classmethod
    def restore(cls, last, focus, history, schema_version=0, revision=0):
        if schema_version not in (0, SCHEMA_VERSION):
            raise ValueError("Unsupported session schema")
        last = dict(last or {})
        if last.get("tool") == "weekly_diagnosis":
            active = last.get("active_result_id") or last.get("result_id")
            if active:
                last.update(result_id=active, active_result_id=active)
        return cls(revision, last, focus or [], (history or [])[-HISTORY_LIMIT:])

    @property
    def preview(self):
        last = self.last
        if last.get("tool") == "weekly_diagnosis" and (
            last.get("displayed_result_id") or "displayed_effective_params" in last
        ):
            return {
                "result_id": last.get("displayed_result_id"),
                "effective_params": last.get("displayed_effective_params") or {},
            }
        return {}

    def snapshot(self):
        from engine.reply_state import previous

        return deepcopy(
            {
                "schema_version": SCHEMA_VERSION,
                "revision": self.revision,
                "last": self.last,
                "focus": self.focus,
                "history": self.history,
                "preview": self.preview,
                "previous_reply": previous(self.history),
            }
        )

    def append_reply(self, question, answer, presentation):
        self.history.extend(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer, "presentation": presentation or {}},
            ]
        )
        del self.history[:-HISTORY_LIMIT]

    def backfill(self, rid, question):
        last = self.last or {"tool": None, "answer_head": ""}
        if self.preview:
            last["displayed_result_id"] = str(rid)
        else:
            last["result_id"] = str(rid)
            if last.get("tool") == "weekly_diagnosis":
                last["active_result_id"] = str(rid)
            if question:
                last["question"] = question
        last["recorded_at"] = time()
        self.last = last

    def remember(self, question, out, params, record_history):
        """Reduce one finalized answer, including its private ledger updates."""
        tool = out.get("tool")
        result = out.get("result") or {}
        kind = result.get("kind")
        last = self.last
        snapshots = out.pop("_snapshots", last.get("snapshots", []))
        # road_decision can explicitly resume a suspended weekly subject.
        # A preview of that subject still belongs to its original baseline.
        suspended = last.get("suspended_road") or {}
        source = (out.get("trace") or {}).get("source_result_id")
        if source and suspended.get("result_id") == source:
            if tool == "weekly_diagnosis" and result.get("preview") and not result.get("needs_user"):
                self.last = last = suspended
            elif kind == "road_audit":
                last = suspended
        if last.get("tool") == "weekly_diagnosis":
            if kind == "road_clarify":
                last["road_unresolved"] = True
            elif kind == "road_audit":
                parent = last["result"]
                last["result"] = dict(
                    parent, road_context=dict(parent["road_context"], audit=result["scope"])
                )
        if "_pending_scope" in out:
            last.update(
                pending_scope=out.pop("_pending_scope"), pending_reason=out.pop("_pending_reason", None)
            )
        elif out.get("via") == "structured-turn" and tool == "general":
            # A projection can refer to an older parent without activating it.
            last.update(
                snapshots=snapshots,
                pending_scope=None,
                pending_reason=None,
                displayed_result_id=out.get("result_id"),
                projection=result if result.get("compared_scopes") else None,
            )
            if result.get("compared_scopes"):
                last["linked_pair"] = result["parents"]

        if tool in ("general", "capability"):
            if out.get("via") != "conversation":
                self._remember_read(result)
        elif not result.get("needs_user"):
            if tool == "weekly_diagnosis" and result.get("preview") and last.get("tool") == tool:
                active = last.get("active_result_id") or last.get("result_id")
                last.update(
                    result_id=active,
                    active_result_id=active,
                    displayed_result_id=out.get("result_id"),
                    displayed_effective_params=params,
                )
            else:
                self.last = self._checkpoint(out, result, params, snapshots)

        # Consultation references live for one subsequent turn. They carry no
        # authorization and never change the underlying analytical card.
        self.last.pop("consultation", None)
        if reference := out.pop("_consultation", None):
            self.last["consultation"] = reference
        # Keep the clarification as dialogue, not a replacement result.
        # descriptor marks it non-substantive; the verified anchor stays put.
        if record_history and (not result.get("needs_user") or kind == "road_clarify"):
            from engine.reply_state import MAX_TEXT, descriptor

            answer = str(out.get("answer") or "").strip()
            if answer:
                self.append_reply(question, answer[:MAX_TEXT], descriptor(out))

    def _remember_read(self, result):
        last = self.last
        kind = result.get("kind")
        if (
            kind == "result_analysis"
            and result.get("view")
            and last.get("result_id") == result.get("source_result_id")
        ):
            last["last_read"] = {k: result[k] for k in ("view", "op", "positions")}
            last.pop("hour_focus", None)
            if (
                result["view"] == "hours"
                and result["op"] in ("pick", "min", "max")
                and len(result.get("items") or []) == 1
            ):
                item = result["items"][0]
                last["hour_focus"] = {
                    "hour": int(item["label"].split(":")[0]),
                    "mean_mph": item["value"],
                    "n_valid": item["n_valid"],
                }
        if kind == "knowledge":
            last["knowledge_sources"] = result.get("sources", [])
        if kind == "realtime_unavailable":
            last["realtime_unavailable"] = True
        if result.get("speed_draft") or last.get("speed_draft"):
            last["speed_draft"] = result.get("speed_draft")
        pending_map = result.get("pending_map") or (kind == "knowledge" and last.get("pending_map"))
        if any(result.get(k) or last.get(k) for k in ("pending_map", "road_search", "pending_day")):
            last.update(
                road_search=result.get("road_search"),
                pending_day=result.get("pending_day"),
                pending_map=bool(pending_map),
            )

    def _checkpoint(self, out, result, params, snapshots):
        last = self.last
        tool = out.get("tool")
        rec = {
            "tool": tool,
            "answer_head": " ".join((out.get("answer") or "").split())[:160],
            "snapshots": snapshots,
            "linked_pair": last.get("linked_pair") if snapshots else None,
            "result": result,
            "effective_params": params,
        }
        for key in ("date", "date_from", "date_to", "road", "sensor_id", "hour", "kind"):
            if result.get(key) is not None:
                rec[key] = result[key]
        if tool == "weekly_diagnosis":
            # An explanatory read can refer to a displayed example without
            # printing its ID again. Keep its provenance, never a hidden row.
            ctx = result.get("road_context") or {}
            before = last.get("result") or {}
            trace = out.get("trace") or {}
            member_scope = ctx.get("selected")
            if (member_scope and len(member_scope) == 1 and ctx.get("sections") == ["explain"]
                    and trace.get("query_executed") is False and not ctx.get("audit")
                    and last.get("result_id") and trace.get("source_result_id") == last["result_id"]
                    and not (last.get("displayed_result_id") or last.get("road_unresolved"))
                    and result.get("road_revision") and result["road_revision"] == before.get("road_revision")
                    and member_scope == (before.get("road_context") or {}).get("selected")
                    and self.history):
                from engine import observations
                prior = self.history[-1]
                meta = prior.get("presentation") or {}
                text = prior.get("content") or ""
                if (prior.get("role") == "assistant" and meta.get("kind") == "road_week"
                        and not meta.get("truncated") and " ".join(text.split())[:160] == last.get("answer_head")):
                    ids = set(observations.SENSOR.findall(text))
                    if len(ids) == 1 and any(row["name"] == member_scope[0] and
                            ids.issubset(row.get("site_ids", ())) for row in before.get("items", ())):
                        rec["displayed_member"] = ids.pop()
            # Follow the resolver's bounded history, keeping the analytical
            # tables private to this session and never nesting their history.
            if history := result.get("road_history"):
                source = last if last.get("tool") == tool else last.get("suspended_road") or {}
                tables = (dict(source.get("result") or {}, road_history=[]),
                          *(source.get("road_snapshots") or ()))
                rec["road_snapshots"] = [
                    next((table for table in tables if table.get("road_context") == context), {})
                    for context in history
                ]
            # Starting a road analysis intentionally closes the editable point
            # ledger. Retain only the immediately preceding verified observation
            # for explaining metric compatibility. No query or UI authority.
            if last.get("tool") == "verified_query" and not any(
                last.get(k) for k in ("pending_scope", "projection", "pending_day", "pending_map")
            ):
                ref = last.get("displayed_result_id") or last.get("result_id")
                points = last.get("snapshots") or ()
                if ref and points and points[-1].get("id") == ref:
                    rec["observation_anchor"] = points[-1]
        else:
            suspended = last.get("suspended_road")
            if last.get("tool") == "weekly_diagnosis" and not last.get("road_unresolved"):
                suspended = {
                    k: last.get(k)
                    for k in ("result_id", "active_result_id", "result", "tool", "recorded_at",
                              "answer_head", "effective_params", "question", "kind", "road_snapshots")
                }
            if suspended:
                rec["suspended_road"] = suspended
        prior = last.get("result") or {}
        if result.get("kind") == prior.get("kind") == "observed_speed" and not last.get(
            "realtime_unavailable"
        ):
            mean = {k: prior.get(k) for k in ("date", "scope_label", "mean_mph", "n_valid")}
            mean["result_id"] = last.get("result_id")
            focus = last.get("hour_focus")
            if focus and list(result.get("hours_filter") or []) == [focus["hour"], focus["hour"] + 1]:
                label = prior["scope_label"].split(" · ")[0] + f" · {focus['hour']:02d}:00"
                mean.update(focus, scope_label=label)
            rec["prior_mean"] = mean
        if result.get("analysis"):
            rec["last_read"] = {k: result["analysis"][k] for k in ("view", "op", "positions")}
        if out.get("result_id"):
            rec["result_id"] = out["result_id"]
            if tool == "weekly_diagnosis":
                rec["active_result_id"] = out["result_id"]
        return rec

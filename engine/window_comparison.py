"""One scoped relation for comparison labels, numerical prose and charts."""

from functools import partial
from engine.turn_view import local
from engine.road_delivery import table


def relation(out, previous):
    r = out["result"]
    t = out["trace"]
    before = previous.get("result") or {}
    parent = t.get("source_result_id")
    if (
        not t.get("query_executed")
        or not parent
        or parent not in (previous.get("active_result_id"), previous.get("result_id"))
        or before.get("kind") != "road_week"
        or before.get("road_revision") != r.get("road_revision")
    ):
        return None
    from engine.visualizations.roads import scope_compare

    # Recheck the parent binding even when the presenter already computed the join.
    return out.get("_comparison") or scope_compare(before, r)


def _label(side, t):
    h, k = side["hours"]
    label = f"{h:02d}:00–{k:02d}:00"
    weekdays = side.get("weekdays")
    if weekdays:
        names = t(
            "一二三四五六日",
            ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
            ["T2", "T3", "T4", "T5", "T6", "T7", "CN"],
        )
        label += " · " + t("周", "", "") + ", ".join(names[w] for w in weekdays)
    for key, sign in (("exclude_dates", "−"), ("include_dates", "+")):
        if side.get(key):
            label += " " + sign + ", ".join(str(d) for d in side[key])
    return label


def project(state, out):
    plan = state["validated"]["road"]
    r = out["result"]
    c = r["road_context"]
    sections = set(c["sections"])
    delivery = c.get("delivery") or plan.get("delivery") or {}
    if (
        plan.get("mode") != "follow"
        or plan.get("measure")
        or r.get("preview")
        or c.get("selected")
        or not r.get("items")
        or plan.get("style") == "brief"
        or delivery.get("form", "normal") not in ("table", "normal", "text")
        or any(delivery.get(k) for k in ("lines", "chars", "sentences", "fields"))
        or not (
            sections <= {"ranking", "explain"}
            and plan.get("view") == "scope_compare"
        )
    ):
        return None
    try:
        data = relation(out, state["last"])
    except (ValueError, KeyError, TypeError):
        return None
    if not data or data["scope"]["before"] == data["scope"]["after"]:
        return None
    t = partial(local, state["lang"])

    def side(row, key):
        drop = row[key + "_drop"]
        rank = row[key + "_rank"]
        if drop is None:
            return t("覆盖不足", "Insufficient coverage", "Thiếu dữ liệu")
        return (f"#{rank}" if rank else "—") + f" · {drop:+.2f}"

    labels = [_label(data["scope"][k], t) for k in ("before", "after")]
    rows = sorted(data["datasets"]["roads"], key=lambda v: v["after_rank"] or 9999)
    chosen = {i["name"] for i in r["items"]}
    headers = [
        t(
            "邻近道路 · 名次及降速 (mph)",
            "Nearby road · rank and speed loss (mph)",
            "Đường gần nhất · hạng và mức giảm (mph)",
        ),
        t("原范围 ", "Previous ", "Trước ") + labels[0],
        t("新范围 ", "New ", "Sau ") + labels[1],
    ]
    rendered = [
        [row["name"], side(row, "before"), side(row, "after")]
        for row in rows
        if row["name"] in chosen
    ]
    if not rendered or len(rendered) != len(chosen):
        return None
    if delivery.get("form") == "text":
        text = "\n\n".join(
            name
            + " · "
            + headers[1]
            + " "
            + left
            + " mph → "
            + headers[2]
            + " "
            + right
            + " mph"
            for name, left, right in rendered
        )
    else:
        text = table(headers, rendered)
    if not text:
        return None
    summary = data["summary"]
    if (
        delivery.get("form") != "table"
        and plan.get("style") != "table"
        and all(summary.values())
    ):
        text = (
            t("降速第一名", "Largest speed loss", "Giảm tốc nhiều nhất")
            + " · "
            + summary["before_leader"]
            + " → "
            + summary["after_leader"]
            + "\n\n"
            + text
        )
    out["trace"].update(
        composition="verified_scope_comparison", compared_leaders=summary
    )
    out["_comparison"] = data
    out["answer"] = text
    return out

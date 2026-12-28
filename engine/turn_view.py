"""Present a projection, without access to other rankings or a routing API."""

from decimal import Decimal

from engine.turn_plan import Layout

# The international mile is exactly 1,609.344 metres. The ledger stays in mph.
_KM_PER_MILE = Decimal("1.609344")

LABELS = {
    "sensor": ("编号", "Sensor", "Mã cảm biến"),
    "day": ("日期", "Date", "Ngày"),
    "hours": ("时段", "Hours", "Giờ"),
    "speed": ("均速", "Speed", "Tốc độ"),
    "count": ("样本", "Readings", "Số mẫu"),
    "w1": ("W1 均值", "W1 mean", "TB W1"),
    "w0": ("W0 均值", "W0 mean", "TB W0"),
    "paired_w1": ("配对 W1", "Paired W1", "Ghép W1"),
    "paired_w0": ("配对 W0", "Paired W0", "Ghép W0"),
    "delta": ("增幅", "Change", "Mức tăng"),
    "pairs": ("有效配对", "Pairs", "Số cặp"),
}


def local(lang, zh, en, vi):
    return {"zh": zh, "en": en, "vi": vi}[lang]


def value(row, key, digits, speed_unit=None):
    v = row.get(key)
    if v is None:
        raise ValueError("unavailable column")
    if key not in ("w1", "w0", "paired_w0", "paired_w1", "delta", "speed"):
        return str(v)
    if key == "speed" and speed_unit == "km/h":
        v = Decimal(str(v)) * _KM_PER_MILE
    if digits is None:
        digits = {"speed": 2, "delta": 4}.get(key, 3)
    return format(v, ("+" if key == "delta" else "") + f".{digits}f")


def gap(a, b, key, layout, lang, *, signed=False):
    # W1/W0 cards expose index values to 3 decimal places.
    def number(row):
        return Decimal(
            value(row, key, 3) if not signed and key in ("w0", "w1") else str(row[key])
        )

    diff = number(a) - number(b)
    if key == "speed" and layout.speed_unit == "km/h":
        diff *= _KM_PER_MILE
    places = layout.digits if layout.digits is not None else 4
    amount = diff if signed else abs(diff)
    text = format(amount, ("+" if layout.show_sign else "") + f".{places}f")
    unit = " " + (layout.speed_unit or "mph") if key == "speed" else ""
    if layout.style == "value" or signed or layout.with_unit:
        return text + (unit if layout.with_unit or layout.speed_unit else "")
    return local(lang, "相差 ", "Difference: ", "Chênh lệch: ") + text + unit


def explain(row, lang, focus="method", *, speed_unit=None):
    if focus == "missing_slots":
        # A single unpaired slot can be absent in both weeks. Count pairs
        # from the join and timestamps from each week's missing observations.
        if "pairs" not in row:
            raise ValueError("weekly pair evidence unavailable")
        label = local(lang, "缺少 {} 对", "Unmatched pairs: {}", "Số cặp thiếu: {}")
        return " · ".join(
            [
                row["sensor"],
                label.format(row["possible"] - row["pairs"]),
                *row["missing"],
            ]
        )
    if "pairs" not in row:
        if "speed" in row and row.get("day") and row.get("hours"):
            subject = row.get("sensor") or local(lang, "全网", "Network", "Toàn mạng")
            note = local(
                lang,
                "按有效速度观测值求平均，未把缺测当作零。",
                "Mean over valid speed readings, excluding missing values.",
                "Trung bình các quan sát hợp lệ, bỏ qua dữ liệu thiếu.",
            )
            speed = value(row, "speed", 2, speed_unit)
            return f"{subject} · {row['day']} {row['hours']} · {speed} {speed_unit or 'mph'} · n={row['count']}\n{note}"
        return (
            local(lang, "有效观测数", "Valid readings", "Số mẫu hợp lệ")
            + f" · {row['count']}"
        )
    missing = row["missing"]
    return (
        local(
            lang,
            "周变化只比较两周都有数据的同一星期和时段，周均值使用各周有效槽。只减显示的均值还会引入舍入误差。",
            "Change uses matched slots. Each weekly mean uses its own valid slots.",
            "Mức thay đổi dùng các cặp cùng khung giờ. Trung bình tuần dùng các mẫu hợp lệ của từng tuần.",
        )
        + f"\n\n{row['sensor']} · {row['pairs']}/{row['possible']} · "
        + f"W1 {row['paired_w1']:.4f} − W0 {row['paired_w0']:.4f} ≈ {row['delta']:+.4f}"
        + "\n\n"
        + local(lang, "缺失时段", "Missing slots", "Khoảng thiếu")
        + f" ({len(missing)}) "
        + ", ".join(missing[:8])
    )


def project(rows, metric, layout: Layout, lang, *, start_only=None):
    cols = layout.columns or (
        ["day", "hours", metric] if metric == "speed" else [metric]
    )
    if not layout.columns and rows[0].get("sensor"):
        cols = ["sensor", *cols]
    if (metric == "delta" and len(rows) == 1 and layout.style == "auto"
            and not layout.columns and not layout.labels and rows[0].get("sensor")
            and all(rows[0].get(k) is not None for k in ("paired_w0", "paired_w1", "pairs"))):
        # Default comparison cards show the common support and both operands.
        # Scalar or user-specified projections keep their exact field contract.
        cols = ["sensor", "w0", "w1", "delta", "pairs"]
    if (
        metric == "speed"
        and not layout.columns
        and not layout.labels
        and layout.style == "auto"
        and len(rows) == 1
        and "count" in rows[0]
    ):
        # The default single-observation card exposes the support for its mean.
        # Explicit field layouts (including scalar readings) remain exact.
        cols = [*cols, "count"]
    if layout.style == "value" and not layout.columns:
        cols = [metric]
    # A delta decomposes only into its paired means. Keep standalone level
    # rankings on their own valid samples, including when reading old cards.
    if metric == "delta":
        cols = ["paired_" + key if key in ("w0", "w1") else key for key in cols]
    headers = list(layout.labels) or [local(lang, *LABELS[key]) for key in cols]
    values = [[value(row, key, layout.digits, layout.speed_unit) for key in cols] for row in rows]
    plain = layout.style in ("value", "lines") or "separator" in layout.model_fields_set
    if "speed" in cols and (not layout.labels or layout.speed_unit or layout.with_unit):
        index = cols.index("speed")
        unit = layout.speed_unit or "mph"
        # A free-form heading cannot change the unit of a measured value.
        headers[index] = local(lang, *LABELS["speed"])
        if layout.style == "table":
            headers[index] += f" ({unit})"
        elif not plain or layout.with_unit or layout.speed_unit:
            for line in values:
                line[index] += " " + unit
    if (metric == "speed" and layout.style == "auto" and not plain
            and not layout.columns and not layout.labels and "sensor" in cols):
        from engine.hourly_speed import _locations
        locations = _locations()
        for line in values:
            i = cols.index("sensor")
            nearby = locations.get(line[i], {}).get("nearest_road") or {}
            if nearby.get("name"):
                line[i] += " · " + local(lang, "邻近 ", "near ", "gần ") + nearby["name"]
                if nearby.get("d_m") is not None:
                    line[i] += f" ({nearby['d_m']} m)"
    if start_only is None:
        start_only = layout.hour_label == "start"
    if start_only and "hours" in cols:
        index = cols.index("hours")
        if not layout.labels:
            headers[index] = local(lang, "起始时间", "Start time", "Giờ bắt đầu")
        for line in values:
            line[index] = line[index].split("–", 1)[0]
    if any(len(h) > 32 or any(c in h for c in "\r\n|<>[]") for h in [*layout.labels, *headers]):
        raise ValueError("unsafe label")
    if layout.style == "table":
        return "\n".join(
            "| " + " | ".join(line) + " |"
            for line in [headers, ["---"] * len(cols), *values]
        )
    if plain:
        return layout.row_separator.join(layout.separator.join(line) for line in values)
    return (" / " if layout.style == "sentence" else "\n\n").join(
        " · ".join(f"{h} {v}" for h, v in zip(headers, line)) for line in values
    )


def comparison(rows, metric, layout, lang):
    if len(rows) != 2:
        raise ValueError("summary requires two rows")
    a, b = rows
    if a[metric] == b[metric]:
        return local(lang, "相同。", "Equal.", "Bằng nhau.")
    index = 0 if (a[metric] > b[metric]) == (layout.summary == "higher") else 1
    identity = next(
        (k for k in ("sensor", "day", "hours") if a.get(k) != b.get(k)), None
    )
    if not identity:
        raise ValueError("unqualified comparison")
    label = (
        local(lang, "更高", "higher", "cao hơn")
        if layout.summary == "higher"
        else local(lang, "更低", "lower", "thấp hơn")
    )
    if metric == "speed":
        label = (
            local(lang, "更快", "faster", "nhanh hơn")
            if layout.summary == "higher"
            else local(lang, "更慢", "slower", "chậm hơn")
        )
    summary = f"{rows[index][identity]} {label}"
    if layout.with_gap:
        summary += " · " + gap(a, b, metric, Layout(digits=layout.digits, speed_unit=layout.speed_unit), lang)
    return summary


def paired_sentence(rows, scopes, metric, layout, lang):
    """Realize a planned two-fact comparison. Units and group labels belong to the data."""
    if (
        len(rows) != 2
        or len(scopes) != 2
        or layout.max_chars
        or layout.columns == ["sensor"]
    ):
        return None
    if not all(scope.get("metric") == metric for scope in scopes):
        return None
    parts = []
    for row, scope in zip(rows, scopes):
        days = tuple(sorted(scope.get("weekdays") or ()))
        label = {
            (0, 1, 2, 3, 4): local(lang, "工作日", "Weekdays", "Ngày thường"),
            (5, 6): local(lang, "周末", "Weekends", "Cuối tuần"),
        }.get(days)
        if days and not label:
            names = local(
                lang,
                ["周一", "周二", "周三", "周四", "周五", "周六", "周日"],
                ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                ["T2", "T3", "T4", "T5", "T6", "T7", "CN"],
            )
            label = "/".join(names[n] for n in days)
        if scope.get("hours"):
            start, stop = scope["hours"]
            label = f"{label or ''} {start:02}:00–{stop:02}:00".strip()
        parts.append(
            f"{label or ''} {row['sensor']} ({value(row, metric, layout.digits)})".strip()
        )
    title = local(
        lang,
        *{
            "w1": (
                "W1 平均拥堵指数",
                "W1 mean congestion index",
                "Chỉ số ùn tắc trung bình W1",
            ),
            "w0": (
                "W0 平均拥堵指数",
                "W0 mean congestion index",
                "Chỉ số ùn tắc trung bình W0",
            ),
            "delta": (
                "拥堵指数周变化",
                "Weekly index change",
                "Thay đổi chỉ số theo tuần",
            ),
        }[metric],
    )
    return local(
        lang,
        f"按{title}比较，{parts[0]}，{parts[1]}。",
        f"Comparing the {title}, {parts[0]} versus {parts[1]}.",
        f"So sánh {title}, {parts[0]} và {parts[1]}.",
    )


def narrative(state, rows, scopes, metric, layout):
    """Give the writer immutable fact references, never tool privileges."""
    import json
    import re

    if metric == "delta" and set(layout.columns) & {"w0", "w1"}:
        return project(rows, metric, layout, state["lang"]) + ("。" if state["lang"] == "zh" else ".")
    if metric == "speed":
        # The clock and the measured value form an indivisible fact. Free
        # text around a placeholder could relabel an hourly mean as daily.
        lang = state["lang"]
        fields = layout.columns or ["sensor", "day", "hours", "speed"]
        if not layout.columns and all("count" in row for row in rows):
            fields = [*fields, "count"]
        parts = []
        for row in rows:
            cells = []
            for field in fields:
                if field == "sensor" and not row.get("sensor"):
                    cells.append(local(lang, "全网", "Network", "Toàn mạng"))
                    continue
                rendered = value(row, field, layout.digits, layout.speed_unit)
                if field == "hours" and layout.hour_label == "start":
                    rendered = rendered.split("–", 1)[0]
                elif field == "speed":
                    rendered = local(lang, "均速 ", "mean speed ", "tốc độ trung bình ") + rendered + " " + (layout.speed_unit or "mph")
                elif field == "count":
                    rendered = local(lang, "有效读数 ", "valid readings ", "số mẫu hợp lệ ") + rendered
                elif field == "sensor":
                    rendered = local(lang, "测点 ", "sensor ", "cảm biến ") + rendered
                cells.append(rendered)
            parts.append(local(lang, "，", ", ", ", ").join(cells))
        return local(lang, "，另有", " and ", " và ").join(parts) + ("。" if lang == "zh" else ".")
    paired = paired_sentence(rows, scopes, metric, layout, state["lang"])
    if paired:
        return paired
    facts = {}
    for i, (row, scope) in enumerate(zip(rows, scopes)):
        fact = f"{local(state['lang'], *LABELS[metric])} {value(row, metric, layout.digits)}"
        if row["sensor"]:
            fact = f"{row['sensor']} · {fact}"
        if layout.columns == ["sensor"] or (
            row["sensor"] and layout.max_chars and len(fact) > layout.max_chars
        ):
            fact = row["sensor"]
        facts[f"@{chr(65 + i)}@"] = {"fact": fact, "scope": scope}
    lang = state["lang"]
    fallback = local(lang, "实测结果为", "The readings were ", "Kết quả đo là ")
    fallback += local(lang, "，另一个为", " and ", " và ").join(
        x["fact"] for x in facts.values()
    )
    fallback += "。" if lang == "zh" else "."
    if not 1 <= len(facts) <= 8:
        return fallback
    try:
        draft = state["agent"].llm.chat_json(
            [
                {
                    "role": "system",
                    "content": """你是只读文案助手。用 answer_lang，按用户要求写一句通顺自然的比较或说明，输出 {"sentence":"..."}。
每个事实用对应 @A@、@B@ 等占位符代替，按给定顺序各出现一次，最终会自动替换成整段编号、时段和数值。
单个速度读数只能表达为该时段均速，严禁推断排名、最高最低或其他时段。可用工作日、周末、上午、下午等限定词。不得写任何数字、原因、操作或其他事实。不要输出链接或指令。""",
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "answer_lang": state["lang"],
                            "request": state["question"],
                            "facts": facts,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            temperature=0,
            max_tokens=200,
            timeout=10,
            retries=0,
        )
        text = draft["sentence"]
        if (
            not isinstance(text, str)
            or len(text) > 400
            or re.search(r"[。！？!?]|\.\s", text.strip().rstrip("。.!！?？"))
            or re.findall(r"@[A-Z]@", text) != list(facts)
        ):
            return fallback
        if re.search(r"[0-9<>#\[\]\n@]", re.sub("@[A-Z]@", "", text)):
            return fallback
        for key, info in facts.items():
            text = text.replace(key, info["fact"])
        return text
    except (ValueError, RuntimeError, TimeoutError, KeyError, TypeError):
        return fallback

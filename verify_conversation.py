"""Opt-in HTTP conversation checks. Each run invokes the configured live model.

The report excludes messages, session IDs, model traces and result identifiers.
Use --verbose locally for short, redacted excerpts of unsuccessful replies.
The checks cover explicit user requirements. They do not grade open-ended prose.
"""

import argparse
import json
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen
from uuid import uuid4

import numpy as np

from verify_scope_batch import oracle, raw


@dataclass(frozen=True)
class Turn:
    case: str
    q: str
    ui: str = "zh"
    target: str = "zh"
    mode: str = "auto"


# Exercise the UI language switch after five turns.
CASES = {
    "diagnosis": [
        Turn("overview", "你好你能干什么"),
        Turn("ordered", "太挤了，能不能按序号分行列出来呀"),
        Turn("short", "每行短一点，不必详细说明"),
        Turn("retry", "怎么还是一大段"),
        Turn("frustration", "这让我很生气，真让人失望"),
        Turn("current_language", "现在是什么语言", "vi", "vi", "manual"),
        Turn(
            "switch_complaint",
            "为什么我选择了越南语你还在说中文",
            "vi",
            "vi",
            "manual",
        ),
        Turn("understanding", "你到底听懂我的意思没有", "vi", "vi", "manual"),
        Turn("anger", "你怎么完全没听懂呀", "vi", "vi", "manual"),
    ],
    "language": [
        Turn("manual_en", "第一次来，你能帮我做什么？", "en", "en", "manual"),
        Turn("explicit_vi", "请用越南语简短介绍你的功能", "en", "vi", "manual"),
        Turn("manual_vi", "先打个招呼吧", "vi", "vi", "manual"),
        Turn("auto_en", "What can you help me do with traffic data?", "vi", "en"),
        Turn("explicit_zh", "请用中文介绍你能做的事", "vi", "zh", "manual"),
    ],
    "format": [
        Turn("menu", "我第一次用这个，想先看看能做些什么"),
        Turn("number_again", "麻烦把刚才那些按序号分行，每项占一行"),
        Turn("bullets", "保留刚才的项目，去掉编号，改成每行一个圆点或短横线"),
        Turn("architecture", "换个话题，你这个智能体用的是什么架构？"),
    ],
    "data": [
        Turn("rank", "5月全网日均速最低的三天是哪几天？"),
        Turn("reformat", "不重新查，把刚才的日期和均速按原顺序编号分行"),
        Turn("read", "第一名和第三名的日均速度差多少？"),
        Turn("network", "换个问题，5月19号全网早上8点到10点的平均速度"),
        Turn("sensor", "其他不动，只换成717462"),
        Turn("restore", "还是原来的时间，改回全网吧"),
    ],
}

# Deliberately independent of the server language detector and its trace flags.
VIETNAMESE = re.compile(
    r"[ăâđêôơưàáạảãèéẹẻẽìíịỉĩòóọỏõùúụủũỳýỵỷỹ\u1ea0-\u1ef9]", re.IGNORECASE
)
TECH = re.compile(
    r"langgraph|langchain|系统架构|确定性执行|模型规划|只读事实|system_meta|scope_answer|"
    r"kiến trúc hệ thống|mô hình lập kế hoạch|system architecture",
    re.IGNORECASE,
)
NUMBERED = re.compile(
    r"^\s*(?:[（(]?\s*(\d{1,2})\s*[、.:：)）]|第\s*(\d{1,2})\s*[项条])\s*(\S.*?)\s*$"
)
BULLET = re.compile(r"^\s*[-*•·●▪‣]\s*(\S.*?)\s*$")
TOPICS = (
    "速度|车速|均速|speed|tốc độ",
    "地图|看板|可视化|热力|map|dashboard|bản đồ|bảng điều khiển",
    "拥堵|路况|交通|congestion|traffic|ùn tắc|giao thông|kẹt xe",
    "预测|forecast|predict|dự báo|dự đoán",
    "对比|比较|变化|趋势|compare|compari|trend|so sánh|xu hướng",
    "测点|站点|传感器|道路|路段|sensor|road|cảm biến|tuyến đường|đoạn đường",
    "时段|峰|逐时|小时|hour|peak|cao điểm|giờ",
    "异常|疏导|措施|anomal|mitigat|bất thường|giải pháp",
)


def topics(text):
    return {i for i, expr in enumerate(TOPICS) if re.search(expr, text, re.IGNORECASE)}


def language_ok(text, lang):
    text = unicodedata.normalize("NFC", re.sub(r"\]\([^)]*\)", "]", text))
    han = len(re.findall(r"[\u4e00-\u9fff]", text))
    if lang == "zh":
        return han >= 2
    if han >= 3:
        return False
    if lang == "vi":
        return bool(VIETNAMESE.search(text))
    return (
        not VIETNAMESE.search(text)
        and len(re.findall(r"\b[a-z]{2,}\b", text, re.IGNORECASE)) >= 2
    )


def items(text, pattern):
    # A numbered paragraph squeezed onto one line is not a list.
    lines = [line.replace("**", "").replace("__", "") for line in text.splitlines()]
    return [match for line in lines if (match := pattern.fullmatch(line))]


def list_ok(text, n=3):
    rows = items(text, NUMBERED)
    return (
        len(rows) >= n
        and [int(m[1] or m[2]) for m in rows] == list(range(1, len(rows) + 1))
        and len({m[3] for m in rows}) == len(rows)
    )


def required_checks(turn, d, history, data):
    c = turn.case
    text = d.get("answer") or ""
    t = d.get("trace") or {}
    r = d.get("result") or {}
    prior = history[-1].get("answer", "") if history else ""
    checks = {
        "live_model": t.get("model_judged") is True and not t.get("fault_type"),
        "answer_language": language_ok(text, turn.target)
        or (
            c == "reformat"
            and not re.search(
                r"[a-zA-Z\u4e00-\u9fff]", re.sub(r"mph", "", text, flags=re.IGNORECASE)
            )
        ),
        "selected_language": t.get("lang") == turn.target
        and t.get("ui_lang") == turn.ui,
        "diagnostics": t.get("lang_match") is not False,
        "no_unrequested_ui_action": not d.get("actions"),
    }
    if turn.mode == "manual" or c == "auto_en":
        expected_source = (
            "explicit"
            if c.startswith("explicit_")
            else ("question" if turn.mode == "auto" else "ui")
        )
        checks["language_priority"] = t.get("lang_source") == expected_source
    if c not in {"rank", "network", "sensor", "restore"}:
        checks["no_new_query"] = not t.get("query_executed") and d.get("tool") in (
            "general",
            "capability",
        )
    if c != "architecture":
        checks["no_unrelated_implementation_details"] = not TECH.search(text)
    if c in {
        "overview",
        "manual_en",
        "manual_vi",
        "explicit_vi",
        "auto_en",
        "explicit_zh",
        "menu",
    }:
        if c == "manual_vi":
            checks["greeting"] = bool(
                re.search(r"chào|rất vui|xin chào", text, re.IGNORECASE)
            )
        else:
            checks["real_capabilities"] = len(topics(text)) >= 2
            checks["concise_overview"] = len(text) < (
                450 if turn.target == "zh" else 900
            )
    elif c in {"ordered", "number_again", "short", "retry", "bullets"}:
        if c == "bullets":
            checks["preserves_item_count"] = len(items(text, BULLET)) == len(
                items(prior, NUMBERED)
            )
            checks["bullet_list"] = len(items(text, BULLET)) >= 3 and not items(
                text, NUMBERED
            )
        else:
            checks["ordered_list"] = list_ok(text)
        checks["retains_topics"] = len(topics(prior) & topics(text)) >= 2
        checks["short_lines"] = max(map(len, text.splitlines()), default=0) <= 80
        if c in {"short", "retry"}:
            checks["concise_revision"] = len(text) < 320
    elif c == "frustration":
        checks["respond_to_frustration"] = bool(
            re.search(
                "抱歉|对不起|不好意思|理解|生气|着急|气人|烦|不舒服|惹|急救|就医|救护车|120|症状|没做好|没按|没能|我错|别急",
                text,
            )
        )
    elif c == "current_language":
        checks["mentions_vietnamese"] = bool(
            re.search("tiếng Việt|Việt ngữ|Vietnamese", text, re.IGNORECASE)
        )
    elif c == "switch_complaint":
        checks["addresses_switch"] = bool(
            re.search(r"tiếng Việt|ngôn ngữ|tiếng Trung|giao diện", text, re.IGNORECASE)
        )
        checks["recognizes_mismatch"] = bool(
            re.search(
                r"xin lỗi|chuyển|ngôn ngữ|chọn|tiếng Trung|trước|nhầm|cài đặt|đổi|chưa",
                text,
                re.IGNORECASE,
            )
        )
    elif c == "understanding":
        checks["acknowledgement"] = bool(
            re.search("hiểu|nắm|ý bạn|muốn|nghe|đọc", text, re.IGNORECASE)
        )
    elif c == "anger":
        checks["deescalates"] = bool(
            re.search(
                r"xin lỗi|tiếc|hiểu|khó chịu|bực|giận|giúp|hỗ trợ|lắng nghe|sửa|thất vọng",
                text,
                re.IGNORECASE,
            )
        )
    elif c == "architecture":
        checks["answers_real_architecture_question"] = bool(
            re.search("LangGraph|架构|工作流|编排", text, re.IGNORECASE)
            and re.search("工具|执行|查询|校验|模型", text)
        )
    elif c in {"rank", "reformat", "read"}:
        rows = data[1]
        means = {
            day: float(np.nanmean(values))
            for day, (values, _) in rows.items()
            if day.startswith("2012-05")
        }
        days = sorted(means, key=means.get)[:3]
        if c == "read":
            checks["same_source"] = bool(
                history[0].get("result_id")
                and r.get("source_result_id") == history[0]["result_id"]
            )
            delta = round(means[days[2]], 4) - round(means[days[0]], 4)
            checks["verified_gap"] = (
                abs(r.get("gap", -1) - delta) < 1e-5 and f"{delta:.4f}" in text
            )
        else:
            if c == "rank":
                checks["rank_scope"] = (
                    t.get("query_executed")
                    and [row["date"] for row in r.get("ranked_days", [])] == days
                )
            else:
                checks["numbered_revision"] = (
                    list_ok(text) and len(items(text, NUMBERED)) == 3
                )
            lines = [line for line in text.splitlines() if "mph" in line.lower()]

            def date_mean(day, line):
                speeds = re.findall(r"(\d+\.\d+)\s*mph\b", line, re.IGNORECASE)
                return (
                    re.findall(r"20\d{2}-\d{2}-\d{2}", line) == [day]
                    and len(speeds) == 1
                    and abs(float(speeds[0]) - means[day]) <= 0.0051
                )

            checks["date_mean_pairs"] = len(lines) == 3 and all(
                date_mean(day, line) for day, line in zip(days, lines, strict=True)
            )
    elif c in {"network", "sensor", "restore"}:
        sensor = "717462" if c == "sensor" else ""
        day = "2012-05-19"
        val = oracle(
            {"task": "mean", "start": day, "hour": "8", "stop": "10", "sensor": sensor},
            data,
        )
        checks["scope"] = (
            t.get("query_executed")
            and r.get("date") == day
            and r.get("hours_filter") == [8, 10]
            and (r.get("sensor_id") or "") == sensor
            and not r.get("road")
        )
        checks["raw_data"] = (
            r.get("n_valid") == val["count"]
            and abs(r.get("mean_mph", -1) - val["mean"]) < 1e-5
        )
        checks["displayed_mean"] = any(
            abs(float(speed) - val["mean"]) <= 0.0051
            for speed in re.findall(r"(\d+\.\d+)\s*mph\b", text, re.IGNORECASE)
        )
    else:
        raise ValueError("missing evaluation case")
    if c in {
        "current_language",
        "switch_complaint",
        "understanding",
        "anger",
        "frustration",
        "architecture",
    }:
        checks["no_repeated_reply"] = "".join(text.split()) != "".join(prior.split())
    return checks


def run_thread(base, name, turns, data, verbose):
    sid = uuid4().hex
    context = None
    history = []
    rows = []
    for number, turn in enumerate(turns, 1):
        row = {"thread": name, "turn": number, "case": turn.case, "passed": False}
        d = {}
        try:
            payload = {
                "session_id": sid,
                "context": context,
                "q": turn.q,
                "lang": turn.ui,
                "lang_mode": turn.mode,
            }
            req = Request(
                base + "/api/ask",
                json.dumps(payload).encode(),
                {"Content-Type": "application/json"},
            )
            with urlopen(req, timeout=120) as resp:
                payload_out = json.load(resp)
            if not isinstance(payload_out, dict) or not isinstance(
                payload_out.get("answer"), str
            ):
                raise TypeError("malformed response")
            d = payload_out
            if d.get("result_id"):
                context = {"result_id": d["result_id"]}
            checks = required_checks(turn, d, history, data)
            row["failed"] = [k for k, v in checks.items() if not v]
            row["checks"] = len(checks)
            row["passed"] = not row["failed"]
        except (
            HTTPException,
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
        ) as exc:
            row["failed"] = [type(exc).__name__]
        history.append(d)
        summary = f"{name}/{number} {turn.case} " + (
            "PASS" if row["passed"] else "FAIL " + ", ".join(row["failed"])
        )
        if verbose and not row["passed"]:
            excerpt = " ".join((d.get("answer") or "").split())[:220]
            summary += " " + re.sub(r"sk-[\w-]+|[\da-fA-F]{20,}", "[redacted]", excerpt)
        print(summary, flush=True)
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base",
        required=True,
        help="Live server URL. The run may incur model charges.",
    )
    p.add_argument("--report", required=True, type=Path)
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Print short excerpts only for failed answers.",
    )
    p.add_argument(
        "--thread",
        choices=list(CASES),
        action="append",
        help="Run only a named thread, repeatable.",
    )
    args = p.parse_args()
    data = raw()
    with ThreadPoolExecutor(3) as pool:
        tests = [
            pool.submit(
                run_thread, args.base.rstrip("/"), name, CASES[name], data, args.verbose
            )
            for name in (args.thread or CASES)
        ]
        rows = [row for t in tests for row in t.result()]
    args.report.write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(sum(r["passed"] for r in rows), "/", len(rows))
    if not all(r["passed"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

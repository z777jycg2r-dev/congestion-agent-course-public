# -*- coding: utf-8 -*-
"""确定性回答的三语结构化渲染。

设计原则（2026-12-11）：
1. 只吃 result 里已经实算好的结构化字段，不翻译中文句子、不重算任何数字。
2. 只负责「确定性直返」路径（能力卡/数据出处/状态卡/澄清卡/规则闲聊）；
   经过 synthesize 的工具回答不碰。
3. 返回 None 表示这条 result 没有对应模板，调用方保持原文不动。

禁用：测试集不参与本模块的任何验证。
"""
LANGS = ("zh", "en", "vi")


def _pick(d, lang):
    """取 {zh,en,vi} 字典中的一项；缺项回退 zh，绝不返回别的语言。"""
    if isinstance(d, dict):
        return d.get(lang) or d.get("zh") or ""
    return d or ""


def render(kind, res, lang="zh", question=None):
    """按 result.kind 渲染三语正文；无模板返回 None。"""
    if lang not in LANGS or not isinstance(res, dict):
        return None
    fn = _TEMPLATES.get(kind)
    if not fn:
        return None
    try:
        return fn(res, lang, question)
    except Exception:
        # 渲染失败宁可保持中文原文，也不输出半截缝合文本。
        return None


def _ds_scope(res, lang, question):
    dss = res.get("datasets") or []
    la = next((d for d in dss if d.get("id") == "metr_la"), None)
    if not la:
        return None
    scope = bool(res.get("kind") == "dataset_scope")
    T = {
        "zh": dict(
            scope="当前数据范围为", ability="当前数据为",
            cover="覆盖 %s 至 %s。",
            scope_tail="共 %d 天 / %d 条记录 / %d 条道路（传感器）。",
            ability_tail="可做道路时段分析。",
            chicago="另有芝加哥数据：事故与施工许可按条件统计、筛选与地图标注；另有 %s 单日速度切片。",
            chicago_off="芝加哥旁路当前不可用，我不声称能查询。",
            bound="边界：两地都是静态历史数据，不是实时路况；结论仅适用于有观测的测点和时段。",
        ),
        "en": dict(
            scope="Current data range:", ability="Current dataset:",
            cover="covering %s to %s",
            scope_tail=" — %d days / %d records / %d roads (sensors).",
            ability_tail="Road-by-time analysis is available.",
            chicago="Chicago data is also available: crash and permit records can be filtered, "
                    "counted and mapped; a single-day speed slice for %s is included.",
            chicago_off="The Chicago sidecar is currently unavailable; I make no claim about it.",
            bound="Limit: both are static historical data, not live traffic; results represent "
                  "only the sensors and times observed.",
        ),
        "vi": dict(
            scope="Phạm vi dữ liệu hiện tại:", ability="Bộ dữ liệu hiện tại:",
            cover="phủ từ %s đến %s",
            scope_tail=" — %d ngày / %d bản ghi / %d tuyến (cảm biến).",
            ability_tail="Có thể phân tích theo tuyến và khung giờ.",
            chicago="Ngoài ra còn có dữ liệu Chicago: sự cố và giấy phép thi công có thể lọc, "
                    "thống kê và hiển thị bản đồ; có thêm một lát cắt tốc độ ngày %s.",
            chicago_off="Hiện không truy cập được dữ liệu Chicago; tôi không khẳng định gì về dữ liệu này.",
            bound="Giới hạn: cả hai đều là dữ liệu lịch sử tĩnh, không phải giao thông thời gian thực; "
                  "kết quả chỉ đại diện cho các cảm biến và thời điểm có dữ liệu.",
        ),
    }
    t = T[lang]
    lead = t["scope"] if scope else t["ability"]
    lp, rp = ("（", "）") if lang == "zh" else (" (", ")")
    lines = ["%s %s%s%s%s%s" % (lead, la.get("source") or "METR-LA", lp,
                               t["cover"] % (la.get("start") or "—", la.get("end") or "—"),
                               rp, t["scope_tail"] % (la.get("n_days") or 0,
                                                      la.get("records") or 0,
                                                      la.get("roads") or 0))]
    if not scope:
        lines.append(t["ability_tail"])
    chi = next((d for d in dss if d.get("id") == "chicago"), None)
    if chi:
        lines.append(t["chicago"] % (chi.get("speed_date") or "2023-06-13"))
        lines.append(t["bound"])
    else:
        lines.append({"zh":"洛杉矶历史观测，不提供实时路况。","en":"Historical Los Angeles observations only.","vi":"Chỉ có dữ liệu lịch sử Los Angeles."}[lang])
    return "\n".join(lines)


def _dataset_source(res, lang, question):
    la = None
    for d in (res.get("datasets") or []):
        if d.get("id") == "metr_la":
            la = d
            break
    if not la and res.get("source"):
        la = {"source": res.get("source"), "start": res.get("start"),
              "end": res.get("end"), "records": res.get("records")}
    if not la:
        return None
    T = {
        "zh": ("你问的是数据出处：当前加载 %s（版本 %s），%s 至 %s 的静态历史观测，"
               "共 %d 天 / %d 条记录 / %d 条道路（传感器），时间槽 %d 分钟。\n"
               "边界：不是实时路况；不联网取数；温州 / 杭州未接入。"),
        "en": ("On data provenance: the loaded dataset is %s (version %s), static historical "
               "observations from %s to %s, %d days / %d records / %d roads (sensors), "
               "%d-minute slots.\nLimit: not live traffic, no network fetch; Wenzhou / "
               "Hangzhou are not connected."),
        "vi": ("Về nguồn dữ liệu: bộ đang dùng là %s (phiên bản %s), quan sát lịch sử tĩnh từ %s "
               "đến %s, %d ngày / %d bản ghi / %d tuyến (cảm biến), khe %d phút.\n"
               "Giới hạn: không phải giao thông thời gian thực, không lấy dữ liệu mạng; "
               "Ôn Châu / Hàng Châu chưa được kết nối."),
    }
    return T[lang] % (la.get("source") or res.get("source") or "—",
                      res.get("version") or "—",
                      la.get("start") or res.get("start") or "—",
                      la.get("end") or res.get("end") or "—",
                      res.get("n_days") or 0, res.get("records") or 0,
                      res.get("roads") or 0, res.get("slot_minutes") or 5)


def _runtime_status(res, lang, question):
    pm = res.get("page_mode_i18n") or {}
    page = _pick(pm, lang) or res.get("page_mode_zh") or ""
    no = res.get("not_included_i18n") or {}
    if isinstance(no, dict):
        not_inc = _pick(no, lang) or (no.get("zh") or [])
    else:
        not_inc = no or []
    how = _pick(res.get("how_to_chat_i18n"), lang) or ""
    llm = bool(res.get("llm"))
    model = res.get("model") or "—"
    T = {
        "zh": ("当前页面：%s\n"
               "大模型：%s（%s）\n"
               "不包含：%s\n%s"),
        "en": ("Current page: %s\n"
               "LLM: %s (%s)\n"
               "Not included: %s\n%s"),
        "vi": ("Trang hiện tại: %s\n"
               "Mô hình ngôn ngữ: %s (%s)\n"
               "Không bao gồm: %s\n%s"),
    }
    on = {"zh": "已启用", "en": "enabled", "vi": "đã bật"}[lang]
    off = {"zh": "未启用", "en": "disabled", "vi": "chưa bật"}[lang]
    return T[lang] % (page, on if llm else off, model,
                      "；".join(str(x) for x in not_inc) if not_inc else "—", how)


def _intent_clarify(res, lang, question):
    err = res.get("error") or {}
    code = err.get("code") if isinstance(err, dict) else None
    if code == "planner_unavailable":
        T = {
            "zh": ("这一句没能调用到模型来理解（%s）。不是你的问句不清楚，稍后重试同一句即可；"
                   "本轮不执行任何查询，也不会编数字来凑答案。"),
            "en": ("The intent planner could not be reached (%s). Your question is not unclear — "
                   "retry the same question later. No query was run and no number was invented."),
            "vi": ("Không gọi được bộ hiểu ý định (%s). Câu hỏi của bạn không phải là không rõ; "
                   "hãy thử lại cùng một câu sau. Không có truy vấn nào được chạy và không có số liệu "
                   "được bịa ra."),
        }
        return T[lang] % (err.get("fault_type") or "unknown")
    return None  # 歧义澄清依赖问句细节，交给 synthesize，不套模板


_TEMPLATES = {
    "dataset_scope": _ds_scope,
    "capability_overview": _ds_scope,
    "dataset_source": _dataset_source,
    "runtime_status": _runtime_status,
}


def localize_boundary(out, lang, question, history, last, *, previous=None):
    """Use the same structured facts for the web response and the next turn."""
    import re
    r = out.get("result") or {}
    kind = r.get("kind")

    def tr(zh, en, vi):
        return {"zh": zh, "en": en, "vi": vi}[lang]

    if kind == "memory_facts":
        if re.search(r"(?:刚刚|刚才|上(?:一)?[轮次句]).{0,5}(?:问|说).{0,4}(?:什么|啥)|what did I (?:just |last )?ask|tôi vừa hỏi", question, re.I):
            messages = history()
            if len(messages) < 2:
                return tr("当前会话里还没有上一条问题。", "There is no earlier question in this chat.",
                          "Chưa có câu hỏi trước đó trong cuộc trò chuyện này.")
            prior = previous or messages[-1].get("presentation") or {}
            analysis = last().get("last_read") or {}
            if prior.get("kind") == "result_analysis" and analysis.get("op") == "gap" and len(analysis.get("positions", [])) == 2:
                a, b = analysis["positions"]
                return tr(f"你刚才问的是排名第 {a} 和第 {b} 的差值。",
                          f"You asked for the difference between ranks {a} and {b}.",
                          f"Bạn vừa hỏi chênh lệch giữa hạng {a} và hạng {b}.")
            # Quote the user's own words verbatim, even when the answer language differs.
            quote = messages[-2]["content"]
            return tr(f"你的上一条问题是「{quote}」", f'Your last question was “{quote}”',
                      f'Câu hỏi trước của bạn là “{quote}”')
        if lang != "zh":
            n = r.get("turns_in_current_session", 0)
            limit = r.get("memory_turns_max")
            lines = [tr("", f"I can see {n} previous turns in this chat.",
                        f"Tôi có thể xem {n} lượt trao đổi trước trong cuộc trò chuyện này.")]
            if limit:
                lines.append(tr("", f"I retain up to {limit} turns per session.",
                                f"Tôi lưu tối đa {limit} lượt mỗi phiên."))
            if "context_scope" in r:
                ctx = last()
                scope = [str(ctx[k]) for k in ("date", "date_from", "date_to", "road") if ctx.get(k)]
                if scope:
                    lines.append(tr("", "Last query", "Truy vấn trước") + " · " + " – ".join(scope))
                elif not r.get("available"):
                    lines.append(tr("", "No date or road is selected.", "Chưa chọn ngày hoặc tuyến đường."))
            return " ".join(lines)

    if lang == "zh" or not re.search("[一-鿿]", out.get("answer") or ""):
        return None
    if kind == "out_of_range":
        if r.get("year_out") and r.get("coverage_from") and r.get("coverage_to"):
            year, start, end = r["requested_year"], r["coverage_from"], r["coverage_to"]
            return tr("", f"No data is available for {year}. METR-LA covers {start} to {end}.",
                      f"Không có dữ liệu cho năm {year}. METR-LA có dữ liệu từ {start} đến {end}.")
        if r.get("chicago_scope"):
            return tr("", "Only Los Angeles is available in this dataset.", "Bộ dữ liệu này chỉ có Los Angeles.")
        if r.get("causal_claim"):
            return tr("", "Speed observations alone cannot establish the cause of congestion.",
                      "Chỉ dựa vào tốc độ thì không thể xác định nguyên nhân ùn tắc.")
        if r.get("unsupported_metric"):
            return tr("", "This metric is unavailable. I can check measured speeds or coverage.",
                      "Không có chỉ số này. Tôi có thể tra tốc độ đo được hoặc độ phủ.")
    if kind == "intent_clarify" and (r.get("plan") is not None or r.get("error")):
        return _intent_clarify(r, lang, question) or tr("",
            "Which traffic measure or view do you want for that period? I can show average speed, a ranking or a map.",
            "Bạn muốn xem tốc độ trung bình, bảng xếp hạng hay bản đồ trong khoảng thời gian đó?")

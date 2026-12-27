"""Read-only decision support. No graph edge grants an action or proves a cause."""

from engine import knowledge, knowledge_graph
from engine.measures import MEASURES

# Candidate order is a review priority, not a prediction of intervention efficacy.
POLICIES = {
    "repeated": ("shift", "M02", "ramp"),
    "isolated": ("M03", "M04", "M02"),
    "unresolved": ("M03", "M02"),
}
# The graph links hypotheses to their sources and missing inputs. No assumption
# about ramps, signals or available detours can be made from nearest-road labels.
OPTIONS = {
    "shift": (
        "recurring",
        "若多日需求集中，试行错峰出发。先补分时流量和出行需求，比较峰内及相邻小时延误，防止拥堵前移。",
        "If demand clusters recur, pilot staggered departures. Check hourly counts and travel demand, then compare delays during the peak and in adjacent hours for displaced queues.",
        "Nếu nhu cầu thường xuyên tập trung, thử lệch giờ xuất phát. Cần lưu lượng và nhu cầu theo giờ, so sánh độ trễ trong giờ cao điểm và các giờ liền kề để tránh dời ùn tắc.",
    ),
    "M02": (
        "measures",
        "核实备选路线余量和限行后，再试行分流提示。跟踪主路、支路及全网旅行时间，支路恶化就撤回。全网和支路都改善才算有效。",
        "Check spare capacity and restrictions before piloting diversion advisories. Monitor both routes and stop if side roads deteriorate. Travel times must improve both network-wide and on side roads.",
        "Kiểm tra năng lực còn dư và hạn chế lưu thông trước khi thử hướng dẫn phân luồng. Theo dõi thời gian trên cả hai tuyến, dừng nếu đường nhánh xấu đi. Thời gian đi lại phải giảm trên cả toàn mạng và đường nhánh.",
    ),
    "ramp": (
        "ramp",
        "若确认是入口汇入段，补测匝道流量和排队后再评估匝道控制，兼看主线速度和排队外溢。",
        "Only at a confirmed merge, collect ramp flows and queues before evaluating metering. Monitor mainline speeds and ramp spillback.",
        "Chỉ khi xác nhận điểm nhập dòng, đo lưu lượng và hàng chờ ở đường dẫn trước khi đánh giá điều tiết, theo dõi tốc độ và tràn hàng chờ.",
    ),
    "M03": (
        "incident",
        "核对同方向、同时间的事件记录和占道范围。若确有事故，联动清障和预警，跟踪恢复时间。",
        "Check incident logs and blocked lanes for the same time and direction. If confirmed, coordinate clearance and warnings and track recovery time.",
        "Đối chiếu nhật ký sự cố và làn bị chặn cùng giờ, cùng chiều. Nếu xác nhận, phối hợp giải tỏa, cảnh báo và theo dõi thời gian phục hồi.",
    ),
    "M04": (
        "recurring",
        "核查施工许可和封道时刻。若与降速重合，协商错开作业并提前预告，观察排队及相邻时段延误。",
        "Check work permits and closure times. If they overlap, review rescheduling and advance notices, then monitor queues and adjacent hours.",
        "Kiểm tra giấy phép và giờ đóng đường. Nếu trùng, xem xét đổi giờ thi công và báo trước, theo dõi hàng chờ và độ trễ giờ kế cận.",
    ),
}
# Safety conditions govern whether a pilot can continue. They are separate
# from proving its causal effect and from the library's success metrics.
PILOT_CONTROLS = {
    "M01": dict(
        prerequisite="核实存在可调整的信号控制及反复排队，先排除事故或施工",
        monitor="试验前后同时监测目标方向及其他方向的排队与延误，核查行人过街安全",
        stop_if="影响行人安全或其他方向出现排队外溢",
        response="暂停试验，复核相位及冲突流向",
    ),
    "M03": dict(
        desk_check="查阅事件上报、车道占用和预计清障时间可在后台完成",
        field_response="现场管控范围由事件情况决定，不能承诺无需封路或无需占道",
    ),
    "M02": dict(
        monitor="主路、支路与全网旅行时间",
        stop_if="支路通行恶化",
        response="立即暂停或撤回分流，复核替代通道负荷后再决定是否重试",
    ),
}

EXTRA_INPUTS = {"shift": ["分时流量", "出行需求"], "ramp": ["匝道流量", "匝道排队"]}


def requirements_for_options():
    requirements = {m["id"]: m["required_data"] for m in MEASURES}
    requirements.update(EXTRA_INPUTS)
    return requirements


def add_relations(graph):
    requirements = requirements_for_options()
    for pattern, options in POLICIES.items():
        root = "observation:" + pattern
        graph.add_node(root, kind="observation")
        for priority, key in enumerate(options):
            node = "measure:" + key
            card = "card:" + OPTIONS[key][0]
            graph.add_node(node, kind="measure")
            graph.add_node(card, kind="card")
            graph.add_edge(root, node, rel="CONSIDER", priority=priority)
            graph.add_edge(node, card, rel="SUPPORTED_BY")
            for field in requirements[key]:
                graph.add_node("entity:" + field, kind="entity")
                graph.add_edge(node, "entity:" + field, rel="REQUIRES")


def diagnostic_advice(road, lang="zh", limit=2):
    """Only verified day pairs or an explicit hypothetical qualify as repeated."""
    peak = road.get("peak", {}) if road else {}
    n, down = peak.get("days_total", 0), peak.get("days_down", 0)
    pattern = "unresolved"
    if road is None or (n >= 4 and down > n / 2):
        pattern = "repeated"
    elif n >= 4 and down == 1:
        pattern = "isolated"
    root = "observation:" + pattern
    g = knowledge_graph.graph()
    idx = {"zh": 1, "en": 2, "vi": 3}[lang]
    result = {
        "pattern": pattern,
        "basis": "matched_days" if road else "scenario",
        "days_down": down,
        "days_total": n,
        "paths": [],
        "citations": [],
        "options": [],
    }
    if g is None or root not in g:
        return result
    edges = [
        (edge["priority"], node)
        for _, node, edge in g.out_edges(root, data=True)
        if edge["rel"] == "CONSIDER"
    ]
    for _, node in sorted(edges):
        if len(result["options"]) >= limit:
            break
        key = node.split(":", 1)[1]
        links = list(g.out_edges(node, data=True))
        missing = [v.split(":", 1)[1] for _, v, d in links if d["rel"] == "REQUIRES"]
        if key not in POLICIES[pattern] or set(missing) != set(
            requirements_for_options()[key]
        ):
            continue
        for _, target, edge in links:
            if target != "card:" + OPTIONS[key][0]:
                continue
            if edge["rel"] != "SUPPORTED_BY" or not missing:
                continue
            cid = target.split(":", 1)[1]
            card = knowledge.NOTES.get(cid)
            if not card or lang not in card["i18n"]:
                continue
            result["paths"].append([root, node, target])
            title, _, source = card["i18n"][lang]
            citation = {
                "id": cid,
                "title": title,
                "source": source,
                "href": card["href"],
            }
            result["citations"].append(citation)
            result["options"].append(
                {
                    "id": key,
                    "text": OPTIONS[key][idx],
                    "missing": missing,
                    "actionable": False,
                    "card": cid,
                }
            )
            break
    return result

# -*- coding: utf-8 -*-
"""交通研判知识图谱（GPT 架构评审 + 用户 2026-12-21 要求）。

目标：让对话"接得住"——用户问一个词，能沿图找到该用哪个工具、
需要什么参数、下一步能做什么动作，而不是靠散落正则/词表硬猜。

用现成 networkx（纯 Python，PA 可装）建有向图，不造车。
节点：concept / tool / entity / measure；边：ASKED_BY / ROUTES_TO /
NEEDS / ENABLES / REQUIRES / EXPLAINS。图谱从现有知识卡+工具目录+
措施库自动构建，不引入新的"真值"来源（数据仍以确定性工具为准）。

边界（严格遵守）：
  · 图谱关联观测模式、候选措施、前提与出处，不生成数值或执行动作。
  · 低置信度建议不强制执行；最终工具选择仍走既有 intent_planner。
  · networkx 缺失时图为空，所有方法安全降级为空结果，不影响主流程。
"""
from __future__ import annotations

try:
    import networkx as nx
    _HAS_NX = True
except Exception:
    nx = None
    _HAS_NX = False

# 概念→工具路由映射（基于现有工具语义，人工整理，不凭空发明能力）
_CONCEPT_TO_TOOL = {
    # 日期 / 单日 / 曲线
    "曲线": "daily_profile", "日内": "daily_profile", "逐小时": "daily_profile",
    "某一天": "daily_profile", "单日": "daily_profile", "小时": "analyze_time_slots",
    "早高峰": "analyze_time_slots", "高峰": "analyze_time_slots", "几点": "analyze_time_slots",
    # 排名 / 统计
    "最堵": "dashboard_stats", "最不堵": "dashboard_stats", "排名": "dashboard_stats",
    "低速": "dashboard_stats", "Top10": "dashboard_stats", "全量": "dashboard_stats",
    "看板": "dashboard_stats", "均速": "dashboard_stats", "恶化": "compare_periods",
    "比较": "compare_periods", "对比": "compare_periods", "周对比": "compare_periods",
    # 异常 / 预测
    "异常": "detect_anomalies", "尖峰": "detect_anomalies",
    "预测": "predict_traffic", "未来": "predict_traffic",
    # 地图 / 可视化
    # 注意：「标出来/显示」在追问语境是对上一份结果的动作(open_map)，不是新查询工具。
    # 只把明确要画新地图的"地图"映射到 visualize_map；纯动作词交给 action 层，
    # 避免图谱也把"最堵一天标出来"路由成 visualize_map 而丢掉 day_rank 口径（T12 串线）。
    "地图": "visualize_map", "地图上看": "visualize_map",
    "热力图": "visualize_heatmap", "热点": "visualize_heatmap",
    # 道路 / 档案
    "道路": "road_dossier", "传感器": "road_dossier", "档案": "road_dossier",
    "101": "road_dossier", "哪条路": "query_traffic",
    # 措施 / 知识
    "措施": "retrieve_measures", "疏导": "retrieve_measures", "建议": "retrieve_measures",
    "为什么": "knowledge", "红圈": "knowledge", "覆盖率": "knowledge", "缺测": "knowledge",
}

# 工具需要什么参数（entity 节点）
_TOOL_NEEDS = {
    "daily_profile": ["date", "road_id"],
    "dashboard_stats": ["metric", "date_from", "date_to"],
    "compare_periods": ["date_from", "date_to"],
    "detect_anomalies": ["road_id", "date"],
    "predict_traffic": ["road_id", "horizon"],
    "visualize_map": ["date", "hour"],
    "visualize_heatmap": ["date_from", "date_to"],
    "road_dossier": ["road_id"],
    "query_traffic": ["road_id"],
    "retrieve_measures": ["problem_type"],
}

# 工具→下一步可用动作（避免"最堵/最不堵串线"：下一步必须带 order 口径）
_TOOL_NEXT = {
    "dashboard_stats": ["open_map", "show_curve", "compare_day"],
    "daily_profile": ["open_map"],
    "compare_periods": ["open_map"],
    "visualize_map": ["open_map"],
    "road_dossier": ["query_traffic"],
}

# 措施需要什么数据（从 measures.MEASURES 的 required_data 动态读，这里只列键）
_MEASURE_REQUIRES = ["转向流量", "相位方案", "替代通道剩余容量", "事故标签", "施工许可"]


def build_graph():
    """从现有知识资产构建有向图。返回 networkx.DiGraph 或 None。"""
    if not _HAS_NX:
        return None
    g = nx.DiGraph()
    # 概念→工具
    for concept, tool in _CONCEPT_TO_TOOL.items():
        g.add_node("concept:" + concept, kind="concept")
        g.add_node("tool:" + tool, kind="tool")
        g.add_edge("concept:" + concept, "tool:" + tool, rel="ROUTES_TO")
    # 工具需要参数
    for tool, needs in _TOOL_NEEDS.items():
        g.add_node("tool:" + tool, kind="tool")
        for e in needs:
            g.add_node("entity:" + e, kind="entity")
            g.add_edge("tool:" + tool, "entity:" + e, rel="NEEDS")
    # 工具→下一步动作
    for tool, acts in _TOOL_NEXT.items():
        for a in acts:
            g.add_node("action:" + a, kind="action")
            g.add_edge("tool:" + tool, "action:" + a, rel="ENABLES")
    # 措施→所需数据
    for m in _MEASURE_REQUIRES:
        g.add_node("entity:" + m, kind="entity")
        g.add_edge("tool:retrieve_measures", "entity:" + m, rel="REQUIRES")
    # 知识卡概念共现（同一卡的 terms 词互相连 ASKED_BY）
    try:
        from engine import knowledge
        for _cid, card in (knowledge.NOTES or {}).items():
            terms = str(card.get("terms", "")).split()
            _cn = [t for t in terms if len(t) >= 2][:6]
            for i in range(len(_cn)):
                for j in range(i + 1, len(_cn)):
                    a, b = "concept:" + _cn[i], "concept:" + _cn[j]
                    g.add_node(a, kind="concept"); g.add_node(b, kind="concept")
                    g.add_edge(a, b, rel="ASKED_BY")
                    g.add_edge(b, a, rel="ASKED_BY")
    except Exception:
        pass
    from engine.diagnostic_advice import add_relations
    add_relations(g)
    return g


_G = None
def graph():
    global _G
    if _G is None:
        _G = build_graph()
    return _G


def suggest_tools(question):
    """给定问句，返回 [(tool, matched_concept)]，按图匹配的概念排序。
    只做建议，不执行；调用方仍走既有路由。"""
    g = graph()
    if g is None or not question:
        return []
    q = str(question)
    hits = []
    for concept, tool in _CONCEPT_TO_TOOL.items():
        if concept in q:
            hits.append((tool, concept))
    # 同一工具多概念命中合并，保留最强概念（最长词）
    best = {}
    for tool, concept in hits:
        if tool not in best or len(concept) > len(best[tool]):
            best[tool] = concept
    return sorted(best.items(), key=lambda kv: -len(kv[1]))


def next_actions(tool):
    """给定工具，返回下一步可用动作列表（来自图的 ENABLES 边）。"""
    g = graph()
    if g is None or not tool:
        return []
    n = "tool:" + tool
    if n not in g:
        return []
    return [dst.split(":", 1)[1] for dst in g.successors(n)
            if g.edges[n, dst].get("rel") == "ENABLES"]


def stats():
    g = graph()
    if g is None:
        return {"available": False, "reason": "networkx 未安装"}
    kinds = {}
    for _n, d in g.nodes(data=True):
        k = d.get("kind", "?")
        kinds[k] = kinds.get(k, 0) + 1
    rels = {}
    for _a, _b, d in g.edges(data=True):
        r = d.get("rel", "?")
        rels[r] = rels.get(r, 0) + 1
    return {"available": True, "nodes": g.number_of_nodes(),
            "edges": g.number_of_edges(), "by_kind": kinds, "by_rel": rels}

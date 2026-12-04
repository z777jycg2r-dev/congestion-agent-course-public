"""可回溯措施库（报告 §6「疏导措施如何有依据」）。

边界声明（务必牢记）：
- 这是「小规模、可追溯」的模板库，来源为课程教材/SUMO 官方示例/可核查
  交通工程资料整理。本项目尚未形成城市级正式措施库。
- 常识性建议「不标成已验证方案」；缺少必要数据时只给出需补充的信息与
  人工核查步骤，不给具体数值（如绿灯延长秒数）。
"""

MEASURES = [
    {
        "id": "M01",
        "problem_type": "高峰低速反复出现",
        "suggestion": "检查高峰配时与交叉口排队，优化信号相位",
        "required_data": ["转向流量", "相位方案", "行人需求"],
        "constraints": "需先确认非事故/施工所致",
        "risks": "缺转向流量与相位时，不直接给绿灯延长秒数",
        "source": "交通工程教材/SUMO 官方示例（模板，未城市级验证）",
        "evaluation_metric": "高峰延误、排队长度下降",
    },
    {
        "id": "M02",
        "problem_type": "绕行需求",
        "suggestion": "提供替代通道并评估剩余容量",
        "required_data": ["替代通道剩余容量", "限行信息"],
        "constraints": "替代通道自身负荷需低于阈值",
        "risks": "盲目诱导绕行可能加剧支路拥堵",
        "source": "交通工程教材（模板，未城市级验证）",
        "evaluation_metric": "全网与支路旅行时间同时改善",
    },
    {
        "id": "M03",
        "problem_type": "事故处置",
        "suggestion": "启动事件快速处置流程",
        "required_data": ["事件记录", "占用车道数", "预计清障时间"],
        "constraints": "需事件检测或上报",
        "risks": "无事件记录时无法确认是否事故导致",
        "source": "运维规程（模板）",
        "evaluation_metric": "事件持续时长、受影响里程",
    },
    {
        "id": "M04",
        "problem_type": "施工占道",
        "suggestion": "核查施工计划并发布占道预警",
        "required_data": ["施工计划", "占道许可", "工期"],
        "constraints": "须有正式占道许可",
        "risks": "无许可信息无法确认施工因素",
        "source": "路政公开信息（模板）",
        "evaluation_metric": "投诉量、绕行遵从率",
    },
    {
        "id": "M05",
        "problem_type": "恶劣天气",
        "suggestion": "联动气象预警并降速提示",
        "required_data": ["气象数据", "能见度"],
        "constraints": "需气象接口",
        "risks": "无气象数据无法区分天气因素",
        "source": "气象联动规范（模板）",
        "evaluation_metric": "事故率、通行效率",
    },
]


def retrieve_measures(problem_type: str, known_evidence=None):
    """按问题类型检索措施，并比对已知证据，指出还缺什么数据。

    known_evidence: 已掌握的字段列表，用于判断措施是否「可落地」。
    """
    known = set(known_evidence or [])
    # 双向包含：既支持传规范类型（"高峰低速反复出现"），也支持传自然语言整句
    # （"高峰低速反复出现有什么疏导建议？"）。空串不再误命中全部条目。
    hits = [m for m in MEASURES
            if problem_type and (problem_type in m["problem_type"] or
                                 m["problem_type"] in problem_type)]
    out = []
    for m in hits:
        missing = [d for d in m["required_data"] if d not in known]
        out.append({
            "id": m["id"],
            "problem_type": m["problem_type"],
            "suggestion": m["suggestion"],
            "missing_data": missing,
            "actionable": len(missing) == 0,
            "constraints": m["constraints"],
            "risks": m["risks"],
            "source": m["source"],
            "evaluation_metric": m["evaluation_metric"],
        })
    return {
        "query_problem_type": problem_type,
        "known_evidence": sorted(known),
        "matches": out,
        "note": "常识性建议未标成已验证方案；缺数据时只给补充信息，不给数值。",
    }

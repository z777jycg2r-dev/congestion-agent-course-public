# -*- coding: utf-8 -*-
"""统一意图裁决（2026-12-15 治本改造）。

背景：一天补了 11 批，真实会话仍反复出错（turn1 能力问句被 low_confidence 拦、
turn6 "为啥不能"被 action_plan 当成 open_map 空承诺）。根因不是少补哪个词，
而是规则层拿"词表没命中 / 关键词命中"当判定证据，去否决模型的正确意图。

统一原则（本项目最贵的一条教训，升格为架构规则）：
  1. 模型负责判意图；规则层只在有【正面硬证据】时能否决。
  2. 词表缺席只说明"没认出来"，不等于"判定不是" —— 严禁当否决证据。
  3. 关键词命中（含"多少"/"地图"/"哪些"）只说明话题，不等于用户要执行动作。
  4. 安全底线（工具白名单 / 参数校验 / hard_guard / 数字只工具算）不在此列，照旧硬拦。

本模块提供唯一的正面证据判定，供 intent_planner 与 action_plan 共用，杜绝两套逻辑漂移。
"""
import re

# 正面硬证据：用户真的给出了可执行的确定对象
_ID_RE = re.compile(r"(?:7\d{5}|metr-\d+|20\d{2}-\d{2}-\d{2}|(?:19|20)\d{2}\s*年)")
# 明确动作 + 明确数据对象（必须同时出现，单独一个不算）
_EXEC_VERBS = ("帮我标", "标出来", "标出", "标注", "统计", "查一下", "给我数据",
               "列出来", "算一下", "给我看")
_DATA_OBJECTS = ("事故", "车祸", "许可", "施工", "街道", "成因", "碰撞", "追尾")
# 纯 why/what 疑问词：用户在"问原因/问是什么"，不是在"下执行指令"。
# 注意不含"吗/呢/能不能/可以吗"——那些可能是礼貌请求（"能帮我标出来吗"），
# 不能一棍子排除，否则真动作请求会被误挡。
_ASK_WORDS = ("为什么", "为啥", "为何", "怎么回事", "怎么不能",
              "为啥不能", "为什么不能", "为何不能")


def _norm(q):
    return re.sub(r"\s+", "", (q or "").strip().lower())


def hard_query_evidence(question):
    """正面硬证据：句子里有编号/日期/年份，或明确动作词+数据对象。
    只有这个为真时，规则层才可以把模型的 general/capability 判回查询。
    """
    q = _norm(question)
    if _ID_RE.search(q):
        return True
    verb = any(v in q for v in _EXEC_VERBS)
    obj = any(o in q for o in _DATA_OBJECTS)
    return bool(verb and obj)


def is_asking_not_commanding(question):
    """用户在"问"（为什么/是什么/能不能），不是在"下执行指令"。
    turn6「当天的拥堵状况为啥不能在地图上表现出来」命中这里 → 不进 open_map。
    """
    q = _norm(question)
    return any(w in q for w in _ASK_WORDS)


def capability_question(question):
    """能力/范围问句：问候或"你能做什么/能回答什么"等，不该被低置信度拦。
    turn1「你好你能回答一些什么问题」命中这里。
    """
    q = _norm(question)
    cap = ("你能回答", "你能干", "能回答一些什么", "能做什么", "有什么功能",
           "支持哪些", "能查什么", "能算什么", "你会什么", "你能干嘛")
    return any(w in q for w in cap)

# -*- coding: utf-8 -*-
"""复合问句拆解（老师示例：「哪些道路恶化最明显？主要发生在什么时段？有哪些可行的疏导措施？」）。

只做一件事：把一句包含多个独立子问题的话拆成子句。
**每个子句仍由 TrafficAgent 原有路由/工具执行**，不在本文件重复实现一套意图规则，
避免「换问法就掉线」重演。

判据保守：必须出现多个子句（问号/分号/「另外、还有、以及」等连接），
且至少两个子句落到不同的分析工具上，才认定为复合任务。
"""
import re

_QMARK = re.compile(r"[？?！!；;]+")
_CONNECT = re.compile(r"(?:另外|还有|以及|同时|顺便|再给|再问|接着)")


def split_subquestions(question):
    q = (question or "").strip()
    parts = [p.strip(" ，,。.") for p in _QMARK.split(q) if p.strip(" ，,。.")]
    if len(parts) < 2:
        parts = [p.strip(" ，,。.") for p in _CONNECT.split(q) if p.strip(" ，,。.")]
    return parts[:6]

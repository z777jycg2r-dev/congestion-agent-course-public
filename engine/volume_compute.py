"""One-step forecasts for user-supplied, consecutive five-minute counts."""
import ast
import json
import math
import operator
import os
import re
from statistics import fmean
from urllib.parse import urlsplit
from urllib.request import Request, build_opener

from engine.llm_client import _NoRedirect

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv}
COUNTS = re.compile(r"每5分钟车流量\s*[：:]\s*(.*)$", re.S)


def formula(source):
    """Interpret a bounded numerical expression. No Python code execution."""
    if not isinstance(source, str) or len(source) > 240:
        raise ValueError("公式过长或为空")
    tree = ast.parse(source.strip(), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("公式过于复杂")
    windows = []

    def compile_node(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if math.isfinite(node.value) and abs(node.value) <= 1_000_000:
                return lambda values, end: node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            left, right = compile_node(node.left), compile_node(node.right)
            op = OPS[type(node.op)]
            return lambda values, end: op(left(values, end), right(values, end))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("lag", "mean") and not node.keywords
                and len(node.args) == 1 and isinstance(node.args[0], ast.Constant)):
            n = node.args[0].value
            if type(n) is int and 1 <= n <= 4096:
                windows.append(n)
                if node.func.id == "lag":
                    return lambda values, end: values[end-n]
                return lambda values, end: fmean(values[end-n:end])
        raise ValueError("公式只支持常数、四则运算、lag(n) 和 mean(n)")

    evaluate = compile_node(tree.body)
    if not windows:
        raise ValueError("公式需要引用历史观测")
    return evaluate, max(windows)


def checked(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("预测结果必须是有限非负数")
    return value


def remote(values):
    url = os.environ.get("TRAFFIC_VOLUME_SERVICE", "")
    address = urlsplit(url)
    if address.scheme != "https" or not address.hostname or address.username or address.password:
        raise ValueError("部署者需要配置 HTTPS 预测服务 TRAFFIC_VOLUME_SERVICE")
    payload = {"counts": values, "interval_minutes": 5, "horizon": 1}
    request = Request(url, data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with build_opener(_NoRedirect()).open(request, timeout=10) as response:
        raw = response.read(8193)
    if len(raw) > 8192:
        raise ValueError("在线服务响应过大")
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError("在线服务响应格式错误")
    return checked(result.get("prediction"))


def forecast(method, values, llm):
    if method.strip() == "在线服务":
        return {"path": "online", "prediction": remote(values)}
    explicit = re.search(r"公式\s*[：:]\s*([^\n；;]+)", method)
    if explicit:
        source, path = explicit.group(1), "formula"
    elif method.strip(" \n，。；;:：") in ("", "预测下一时刻交通量", "预测下一个5分钟交通量", "上一时段"):
        source, path = "lag(1)", "builtin"
    else:
        if llm is None:
            raise ValueError("此方法需要启用模型，或直接给出公式，例如 公式：mean(3)")
        plan = llm.chat_json([
            {"role": "system", "content": "编译用户指定的下一时段车流量预测方法。仅返回 JSON，"
             "expression 为使用历史间隔的公式，lag(n) 是前 n 个五分钟时段的计数，"
             "mean(n) 是最近 n 个时段均值。允许数字和四则运算。方法未指定时用 lag(1)。"
             "给不出忠实公式或缺少其他输入时返回空对象。"},
            {"role": "user", "content": method[:500]}], temperature=0, max_tokens=180)
        source = plan.get("expression") if isinstance(plan, dict) else None
        if not source:
            raise ValueError("现有观测或公式操作不足以实现该方法")
        path = "generated"
    evaluate, window = formula(source)
    if len(values) < window:
        raise ValueError(f"该方法至少需要 {window} 个连续时段")
    prediction = checked(evaluate(values, len(values)))
    start = max(window, len(values) - 24)
    errors = [abs(checked(evaluate(values, i)) - values[i]) for i in range(start, len(values))]
    return {"path": path, "formula": source, "prediction": prediction,
            "backtest_slots": len(errors), "mae": fmean(errors) if errors else None}


def answer(question, llm):
    match = COUNTS.search(question)
    if not match:
        return None
    try:
        if len(match[1]) > 40000:
            raise ValueError("最多接收 4096 个时段")
        tokens = re.split(r"[\s,，、]+", match[1].strip())
        if len(tokens) > 4096 or any(not re.fullmatch(r"[0-9]{1,8}", s) for s in tokens):
            raise ValueError("请按时间顺序输入最多 4096 个连续五分钟的非负整数计数")
        values = list(map(int, tokens))
        result = forecast(question[:match.start()], values, llm)
        summary = f"下一个 5 分钟预计 {result['prediction']:.2f} 辆。"
        if result.get("mae") is not None:
            summary += f" 最近 {result['backtest_slots']} 个可检验时段的平均绝对误差为 {result['mae']:.2f} 辆。"
        if result.get("formula"):
            summary += f" 计算公式：{result['formula']}。"
    except (SyntaxError, ArithmeticError, RecursionError):
        raise ValueError("预测公式无效或计算超出数值范围") from None
    result.update(interval_minutes=5, samples=len(values))
    return summary, result

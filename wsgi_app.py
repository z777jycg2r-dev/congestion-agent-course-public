# -*- coding: utf-8 -*-
"""WSGI 入口：给只接受 WSGI 的托管平台用（PythonAnywhere / gunicorn / uWSGI）。

为什么需要它：agent_web.py 基于 stdlib http.server，自己监听端口；而不少
「免费 Python 主机」不给你端口，只导入一个 `application` 可调用对象。
这里复用同一套页面、同一套确定性引擎，不复制任何业务逻辑：
  GET  /            -> web._render_index()（生产页唯一来源 static/index.html）
  GET  /api/info    -> agent_web.build_info(...)
  POST /api/ask     -> TrafficAgent.answer(q)，字段与 http.server 版完全一致
  OPTIONS           -> CORS 预检放行

默认不启用大模型：适配出站网络白名单严格的免费主机，也不含任何密钥。
启用规则（按优先级，全部只判「有没有钥匙」，绝不把钥匙内容写进代码、日志或部署包）：
  1) SJTU_LLM=0/false/no/off  -> 紧急回滚，强制规则调度，即使 .env 还在也不外联；
  2) 没有钥匙（.env 里无 SJTU_API_KEY，环境变量也没有）-> 规则调度；
  3) 其余情况一律自动启用：项目根有 .env 即开，SJTU_LLM=1 只是显式写法，
     不再需要同时设两处。Web worker 读的是 __file__ 同目录的 .env，与工作目录无关。
  4) 可选 SJTU_LLM_PROBE=1：启动时用 8 秒短超时真调一次端点，
     不通就自动退回规则调度，避免「钥匙放上了但连不上，每句等 45 秒超时」。
只要一端不通或密钥缺失，就自动退回确定性规则调度，并在 /api/info 如实标注。
数据路径全部用绝对路径，不依赖进程工作目录。

本地自测：
  python -c "from wsgiref.simple_server import make_server; \
             from wsgi_app import application; \
             make_server('127.0.0.1', 8977, application).serve_forever()"
"""
import ipaddress
import json
import os
import sys
from types import SimpleNamespace
from urllib.parse import urlparse, parse_qs

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import agent_web as web

HDF5 = os.path.join(HERE, "data", "METR-LA.h5")

_args = SimpleNamespace(
    data="metr-la", metr_la=HDF5, csv=None, city=None,
    cutoff="2026-11-06", slot=15, seed=42, version=None,
)
ENV_FILE = os.path.join(HERE, ".env")
LLM_SWITCH = {}


def _flag(name):
    return os.environ.get(name, "").strip().lower()


def read_env_keys(path=None):
    """读 .env 的**键名与非空状态**，返回值里绝不含密钥内容。

    供部署自检脚本与开关判判断复用；调用方只能看到 {键名: True/False}。
    """
    out = {}
    try:
        with open(path or ENV_FILE, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, _, v = line.partition("=")
                k = k.strip()
                if k:
                    out[k] = bool(v.strip().strip('"').strip("'"))
    except (OSError, UnicodeError):
        pass
    return out


def _build_llm(env_file=None):
    """按「钥匙在不在」自动决定生成式开关，SJTU_LLM=0 可一键回滚。

    三种形态（check_llm_switch.py 逐项验证）：
      无 .env / 无钥匙 + 未设开关 -> None，绝不外联；
      有 .env（含钥匙）           -> 自动创建 SJTUClient；
      有 .env 但 SJTU_LLM=0       -> None，紧急回滚，不用删文件。
    """
    path = env_file or os.environ.get("SJTU_ENV_FILE", "").strip() or ENV_FILE
    flag = _flag("SJTU_LLM")
    keys = read_env_keys(path)
    # 按当前后端认密钥：交大=文件/环境变量 SJTU_API_KEY；
    # deepseek=托管端环境变量 DEEPSEEK_API_KEY（不上传 .env、不打印值）。
    provider = (os.environ.get("LLM_PROVIDER", "").strip().lower() or "sjtu")
    if provider in ("deepseek", "deepseek-official", "ds"):
        has_file_key = bool(keys.get("DEEPSEEK_API_KEY"))
        has_env_key = bool(os.environ.get("DEEPSEEK_API_KEY", "").strip())
    else:
        has_file_key = bool(keys.get("SJTU_API_KEY"))
        has_env_key = bool(os.environ.get("SJTU_API_KEY", "").strip())
    env_exists = os.path.isfile(path)

    if flag in ("0", "false", "no", "off"):
        reason = "forced_off"
    elif not (has_file_key or has_env_key):
        reason = "no_key"
    elif flag in ("1", "true", "yes", "on"):
        reason = "forced_on"
    else:
        reason = "auto_on"

    LLM_SWITCH.update({
        "flag": flag or "unset", "reason": reason,
        "provider": provider,
        "env_file_exists": env_exists,
        "key_in_env_file": has_file_key,
        "key_in_environment": has_env_key,
        "env_file_keys": sorted(keys),  # 只给键名
        "probe": _flag("SJTU_LLM_PROBE") in ("1", "true", "yes", "on"),
        "llm_active": False, "model": None,
    })

    if reason in ("forced_off", "no_key"):
        print("[wsgi_app] rule-based mode (%s)" % reason)
        return None
    try:
        from engine.llm_client import SJTUClient
        cli = SJTUClient()
        if LLM_SWITCH["probe"]:
            # /models 是轻量 GET：比一次 chat 补全快得多，也不会消耗生成额度。
            # 端点不通时启动即退回规则调度，不把 45 秒超时留给每个访客。
            cli.models(timeout=8)
            print("[wsgi_app] startup probe OK")
        LLM_SWITCH["llm_active"] = True
        LLM_SWITCH["model"] = cli.model
        print("[wsgi_app] generative chat enabled (%s, %s)" % (reason, cli.model))
        return cli
    except Exception as e:
        # 只记录异常类型，不打印异常正文（鉴权错误体可能含敏感回显）。
        LLM_SWITCH["reason"] = "fallback_off"
        LLM_SWITCH["error_type"] = type(e).__name__
        print("[wsgi_app] LLM unavailable, rule-based fallback: %s" %
              type(e).__name__, file=sys.stderr)
        return None


_ds = web.build_dataset(_args)
_llm = _build_llm()
_agent = web.TrafficAgent(_ds, llm=_llm)
_agent.suggestions = [q for g, q in web.EXAMPLES if g != "边界"]
_agent.runtime = {
    "mode": "interactive",
    "llm": _llm is not None,
    "model": (_llm.model if _llm else "确定性兜底"),
    # 真实值由每个请求的 Host 实算（见 _sync_runtime）；本机 wsgiref 自测默认非公网。
    "public": False,
    "endpoint": "wsgi (local)",
    # 结构性版本指纹：只有带新开关的部署包才会出现 llm_switch。
    "llm_switch": LLM_SWITCH.get("reason"),
}
# 桥接器把请求委托给 agent_web.Handler，类属性必须指向同一实例，
# 否则完整路由（/api/ask / 地图 / 导出 / result_id）拿不到 agent。
web.Handler.agent = _agent
web.Handler.llm = _llm
# 2026-11-24：删掉内嵌第二份首页 PAGE 后，这里不能再引用 web.PAGE。
# 首页由 web.Handler 在每次请求时用 _render_index() 从 static/index.html
# 读取并注入 VI 词典；WSGI 层不需要预渲染缓存，直接委托 Handler 即可。


def _is_public_host(hostname):
    """按 Host 判定公网可达：IP 用 ipaddress.is_global，域名按含点处理。

    只用于状态卡如实自述，不参与任何路由或取数逻辑。
    """
    if not hostname or hostname == "localhost":
        return False
    try:
        return ipaddress.ip_address(hostname.strip("[]")).is_global
    except ValueError:
        return "." in hostname


def _sync_runtime(environ):
    """按请求实算 public / endpoint，避免公网版状态卡还写『只监听本机』。

    仅改显示层三个字段；免费托管一般单 worker，多 worker 时各 worker 在首次
    请求后收敛到同一值。可用环境变量 PUBLIC_BASE_URL 显式覆盖对外地址。
    """
    host = (environ.get("HTTP_HOST") or "").strip()
    hostname = host.split(":")[0].lower()
    public = _is_public_host(hostname)
    override = (os.environ.get("PUBLIC_BASE_URL") or os.environ.get("RENDER_EXTERNAL_URL") or "").strip()
    if override:
        base, public = override, True
    elif public:
        scheme = environ.get("wsgi.url_scheme") or "https"
        base = "%s://%s" % (scheme, host)
    else:
        base = "wsgi (local)"
    _agent.runtime["public"] = public
    _agent.runtime["endpoint"] = base

_CORS = [
    ("Access-Control-Allow-Origin", "*"),
    ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
    ("Access-Control-Allow-Headers", "Content-Type"),
    ("Access-Control-Max-Age", "86400"),
]


def _bytes(obj):
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def _reply(start_response, status, body, ctype="application/json; charset=utf-8",
           extra=None):
    headers = ([("Content-Type", ctype), ("Content-Length", str(len(body)))]
               + _CORS + (extra or []))
    start_response(status, headers)
    return [body]


def application(environ, start_response):
    """PEP 3333 WSGI callable. Export as `application` in the host's WSGI config.

    路由完全委托给 agent_web.Handler（与局域网 http.server 版同一套实现），
    通过轻量 WSGI 桥接器模拟 BaseHTTPRequestHandler 的写接口。这样公网与
    局域网功能逐字一致：地图 / 数据视图 / 导出 / result_id / 会话隔离 /
    Chicago 旁路 / 结构化动作链全部可用，不再是一份自己重写的精简路由。
    """
    if environ.get("PATH_INFO")=="/healthz" and environ.get("REQUEST_METHOD") in ("GET","HEAD"):
        return _reply(start_response,"200 OK",b'{"ready":true}')
    try:
        return _bridge(environ, start_response)
    except Exception as e:
        # 不让托管平台看到裸 traceback，也不吞掉错误
        print("[wsgi_app] unhandled error:", repr(e), file=sys.stderr)
        return _reply(start_response, "500 Internal Server Error",
                      _bytes({"error": "internal error"}))


class _Headers:
    """给 Handler 用的只读头部视图（大小写不敏感）。"""
    def __init__(self, environ):
        self._d = {}
        for k, v in environ.items():
            if k.startswith("HTTP_"):
                self._d[k[5:].replace("_", "-").lower()] = v
        for k, v in (("content-type", environ.get("CONTENT_TYPE")),
                     ("content-length", environ.get("CONTENT_LENGTH"))):
            if v:
                self._d[k] = str(v)

    def get(self, key, default=None):
        return self._d.get(key.lower(), default)

    def __getitem__(self, key):
        return self._d[key.lower()]


class _Bridge:
    """把 WSGI 请求喂给 agent_web.Handler，收集它写出的 HTTP 响应。"""
    def __init__(self, environ):
        import io as _io
        self.command = (environ.get("REQUEST_METHOD") or "GET").upper()
        raw_path = environ.get("PATH_INFO", "/") or "/"
        qs = environ.get("QUERY_STRING") or ""
        self.path = raw_path + (("?" + qs) if qs else "")
        n = int(environ.get("CONTENT_LENGTH") or 0)
        self.rfile = _io.BytesIO(environ["wsgi.input"].read(n) if n > 0 else b"{}")
        self.headers = _Headers(environ)
        self.wfile = _io.BytesIO()
        self._status = "200 OK"
        self._headers = []
        self.client_address = (environ.get("REMOTE_ADDR") or "127.0.0.1", 0)
        self.server = None
        self.request_version = "HTTP/1.1"
        self.close_connection = True

    # --- BaseHTTPRequestHandler 写接口（被 Handler._send 调用）---
    def send_response(self, code, message=None):
        from http.client import responses as _r
        self._status = "%d %s" % (code, message or _r.get(code, ""))

    def send_header(self, keyword, value):
        self._headers.append((str(keyword), str(value)))

    def end_headers(self):
        pass

    def log_message(self, *args):
        pass

    def _finish(self, start_response):
        body = self.wfile.getvalue()
        hdrs = list(self._headers) + _CORS
        # 去掉桥接可能产生重复头，保留第一次出现的
        seen, out = set(), []
        for k, v in hdrs:
            if k.lower() in seen:
                continue
            seen.add(k.lower())
            out.append((k, v))
        if not any(k.lower() == "content-length" for k, _ in out):
            out.append(("Content-Length", str(len(body))))
        start_response(self._status, out)
        return [body]


def _bridge(environ, start_response):
    # 每次请求按真实 Host 同步 runtime（状态卡如实自述公网/本机）
    _sync_runtime(environ)
    if environ.get("PATH_INFO")=="/api/upload":
        size=environ.get("CONTENT_LENGTH") or ""
        if not size.isascii() or not size.isdigit():
            return _reply(start_response,"411 Length Required",_bytes({"error":"需要文件长度"}))
        if len(size)>12 or int(size)>web.upload_service.BODY_LIMIT:
            return _reply(start_response,"413 Payload Too Large",_bytes({"error":"CSV 上限为 10 MiB"}))
    b = _Bridge(environ)
    handler = web.Handler.__new__(web.Handler)
    handler.__dict__.update(b.__dict__)
    # Handler 的方法通过 self 写入响应；把桥接器的 write 接口挂回去
    for name in ("send_response", "send_header", "end_headers", "log_message"):
        setattr(handler, name, getattr(b, name))
    handler.wfile = b.wfile
    handler.rfile = b.rfile
    handler.headers = b.headers
    handler.path = b.path
    handler.command = b.command
    handler.request_version = b.request_version
    handler.client_address = b.client_address
    handler.close_connection = True
    handler.server = None

    method = b.command
    try:
        if method == "OPTIONS":
            handler.do_OPTIONS()
        elif method in ("GET", "HEAD"):
            handler.do_GET()
        elif method == "POST":
            handler.do_POST()
        else:
            return _reply(start_response, "405 Method Not Allowed",
                          _bytes({"error": "use GET/POST"}))
    except Exception as e:
        print("[wsgi_app] handler error:", repr(e), file=sys.stderr)
        return _reply(start_response, "500 Internal Server Error",
                      _bytes({"error": "internal error"}))
    return b._finish(start_response)


if __name__ == "__main__":
    from wsgiref.simple_server import make_server
    port = int(os.environ.get("PORT", "8977"))
    print("WSGI dev server on http://127.0.0.1:%d" % port)
    make_server("127.0.0.1", port, application).serve_forever()

# -*- coding: utf-8 -*-
"""WSGI 入口：给只接受 WSGI 的托管平台用（PythonAnywhere / gunicorn / uWSGI）。

为什么需要它：agent_web.py 基于 stdlib http.server，自己监听端口；而不少
「免费 Python 主机」不给你端口，只导入一个 `application` 可调用对象。
这里复用同一套页面、同一套确定性引擎，不复制任何业务逻辑：
  GET  /            -> web._render_index()（生产页唯一来源 static/index.html）
  GET  /api/info    -> agent_web.build_info(...)
  POST /api/ask     -> Handler.do_POST，默认数据问答使用 LangChain 原生工具调用
  OPTIONS           -> CORS 预检放行

Web 问答需要已配置的模型。SJTU_LLM=0 或缺少所选后端的密钥时，
模型不可用，默认数据问答返回 503。页面和本地数据展示可独立使用。
可选 SJTU_LLM_PROBE=1 在启动时检查模型端点。/api/info 不含密钥。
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
from dotenv import dotenv_values
from werkzeug.wrappers import Request, Response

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
    try:
        return {k: bool(v and v.strip()) for k, v in
                dotenv_values(path or ENV_FILE, encoding="utf-8-sig", interpolate=False).items()}
    except (OSError, UnicodeError):
        return {}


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
    from engine.llm_client import _load_env
    try:
        provider = (_load_env(path).get("LLM_PROVIDER") or "sjtu").strip().lower()
    except (OSError, UnicodeError):
        provider = _flag("LLM_PROVIDER") or "sjtu"
    key_name = {"deepseek": "DEEPSEEK_API_KEY", "deepseek-official": "DEEPSEEK_API_KEY",
                "ds": "DEEPSEEK_API_KEY", "openai-compatible": "LLM_API_KEY"}.get(provider, "SJTU_API_KEY")
    has_file_key = bool(keys.get(key_name))
    has_env_key = bool(os.environ.get(key_name, "").strip())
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
        print("[wsgi_app] chat disabled (%s)" % reason)
        return None
    try:
        from engine.llm_client import SJTUClient
        cli = SJTUClient(env_file=path)
        if LLM_SWITCH["probe"]:
            # /models 是轻量 GET：比一次 chat 补全快得多，也不会消耗生成额度。
            # 端点不通时停用问答，不把 45 秒超时留给每个访客。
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
        print("[wsgi_app] LLM unavailable, chat disabled: %s" %
              type(e).__name__, file=sys.stderr)
        return None


_ds = web.build_dataset(_args)
_llm = _build_llm()
_agent = web.TrafficAgent(_ds, llm=_llm)
_agent.suggestions = [q for g, q in web.EXAMPLES if g != "边界"]
_agent.runtime = {
    "mode": "interactive",
    "llm": _llm is not None,
    "model": (_llm.model if _llm else "—"),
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
        return Response(b'{"ready":true}', mimetype="application/json", headers=_CORS)(environ, start_response)
    try:
        return _bridge(environ, start_response)
    except Exception as e:
        # 不让托管平台看到裸 traceback，也不吞掉错误
        print("[wsgi_app] unhandled error:", repr(e), file=sys.stderr)
        return _reply(start_response, "500 Internal Server Error",
                      _bytes({"error": "internal error"}))


class _Bridge(web.Handler):
    """Use Werkzeug for WSGI and the same handler methods as the local HTTP server."""
    def __init__(self, environ):
        request = Request(environ)
        self.command = request.method
        self.path = request.full_path if request.query_string else request.path
        self.headers = request.headers
        self.rfile = request.stream
        self.client_address = (request.remote_addr or "127.0.0.1", 0)
        self.response = Response(headers=_CORS)
        self.wfile = self.response.stream

    def send_response(self, code, message=None):
        self.response.status_code = code

    def send_header(self, keyword, value):
        self.response.headers[keyword] = str(value)

    def end_headers(self):
        pass


def _bridge(environ, start_response):
    # 每次请求按真实 Host 同步 runtime（状态卡如实自述公网/本机）
    _sync_runtime(environ)
    if environ.get("PATH_INFO") == "/api/ask":
        size = environ.get("CONTENT_LENGTH") or "0"
        if not size.isascii() or not size.isdigit() or len(size) > 12 or int(size) > web.ASK_BODY_LIMIT:
            return _reply(start_response, "413 Payload Too Large", _bytes({"error": "request_too_large"}))
    if environ.get("PATH_INFO")=="/api/upload":
        size=environ.get("CONTENT_LENGTH") or ""
        if not size.isascii() or not size.isdigit():
            return _reply(start_response,"411 Length Required",_bytes({"error":"需要文件长度"}))
        if len(size)>12 or int(size)>web.upload_service.BODY_LIMIT:
            return _reply(start_response,"413 Payload Too Large",_bytes({"error":"CSV 上限为 10 MiB"}))
    handler = _Bridge(environ)
    method = handler.command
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
    return handler.response(environ, start_response)


if __name__ == "__main__":
    from wsgiref.simple_server import make_server
    port = int(os.environ.get("PORT", "8977"))
    print("WSGI dev server on http://127.0.0.1:%d" % port)
    make_server("127.0.0.1", port, application).serve_forever()

"""②层调度层：OpenAI 兼容大模型客户端（stdlib urllib，零第三方依赖）。

只负责「跟模型说话」，不碰任何交通分析逻辑。
- 默认（LLM_PROVIDER 未设或 =sjtu）：交大 API，读 SJTU_API_KEY / SJTU_BASE_URL / SJTU_MODEL。
- LLM_PROVIDER=deepseek：DeepSeek 官方 API，读 DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL /
  DEEPSEEK_MODEL，也接受方案建议的 LLM_BASE_URL / LLM_MODEL。密钥只从环境变量或
  托管端配置读，**绝不写入源码、不打包、不打印**。
- 类名 SJTUClient 与构造签名保持不变，所有既有调用点零改动；本机默认行为逐字不变。
- 提供 chat()（自由文本）与 chat_json()（强制 JSON，用于意图分类）。
- 任何网络/鉴权失败都抛 RuntimeError，由上层 agent 决定降级到确定性路由。
"""

import json
import os
import urllib.error
import urllib.request
from urllib.parse import urlsplit

_ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")


def _load_env():
    # 允许部署者用 SJTU_ENV_FILE 指定钥匙文件（例如 WSGI 主机把 .env 放在家目录），
    # 默认仍是项目根的 .env。只在这里解析路径，不打印任何值。
    path = os.environ.get("SJTU_ENV_FILE", "").strip() or _ENV_PATH
    env = {}
    try:
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, _, v = line.partition("=")
                value = v.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                    value = value[1:-1]
                env[k.strip()] = value
    except FileNotFoundError:
        pass
    # 环境变量优先于 .env（便于临时覆盖）
    _CONFIG_KEYS = ("SJTU_API_KEY", "SJTU_BASE_URL", "SJTU_MODEL",
                    "DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL",
                    "LLM_PROVIDER", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY")
    for k in _CONFIG_KEYS:
        if os.environ.get(k):
            env[k] = os.environ[k]
    return env


def provider_config():
    """按 LLM_PROVIDER 返回 (provider, api_key, base_url, model)。

    sjtu（默认）/ 未设置 → 交大；deepseek → 官方 API。只读配置，不打印任何值。
    """
    env = _load_env()
    provider = (env.get("LLM_PROVIDER") or "sjtu").strip().lower()
    if provider == "openai-compatible":
        base = env.get("LLM_BASE_URL", "").rstrip("/")
        if not base.startswith("https://") or not env.get("LLM_MODEL"):
            raise RuntimeError("请配置 HTTPS LLM_BASE_URL 和 LLM_MODEL")
        return provider, env.get("LLM_API_KEY"), base, env["LLM_MODEL"]
    if provider in ("deepseek", "deepseek-official", "ds"):
        key = env.get("DEEPSEEK_API_KEY")
        base = (env.get("DEEPSEEK_BASE_URL") or env.get("LLM_BASE_URL") or
                "https://api.deepseek.com")
        model = (env.get("DEEPSEEK_MODEL") or env.get("LLM_MODEL") or
                 "deepseek-flash")
        return "deepseek", key, base.rstrip("/"), model
    # 未知 provider 一律回退交大，不猜测、不静默换后端。
    return "sjtu", env.get("SJTU_API_KEY"), (
        env.get("SJTU_BASE_URL") or "https://models.sjtu.edu.cn/api/v1").rstrip("/"), (
        env.get("SJTU_MODEL") or "deepseek-chat")


def _extract_json(text: str):
    """从模型输出里抠出 JSON：先去 ```json 围栏，再尝试整段与子串解析。"""
    if text is None:
        raise ValueError("空响应")
    s = text.strip()
    if s.startswith("```"):
        # 去掉首行围栏与尾行围栏
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    # 整段解析
    try:
        return json.loads(s)
    except ValueError:
        pass
    # 找第一个 { 到最后一个 } 的子串
    a, b = s.find("{"), s.rfind("}")
    if a != -1 and b != -1 and b > a:
        try:
            return json.loads(s[a:b + 1])
        except ValueError:
            pass
    raise ValueError(f"无法从响应解析 JSON：{text[:200]}")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Keep bearer credentials confined to the configured endpoint."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class SJTUClient:
    def __init__(self, api_key=None, base_url=None, model=None):
        provider, cfg_key, cfg_base, cfg_model = provider_config()
        self.provider = provider
        self.api_key = api_key or cfg_key
        self.base_url = (base_url or cfg_base).rstrip("/")
        endpoint = urlsplit(self.base_url)
        if (endpoint.scheme != "https" or not endpoint.hostname or endpoint.username is not None
                or endpoint.password is not None or endpoint.query or endpoint.fragment):
            raise RuntimeError("模型地址必须是 HTTPS 根路径，不包含凭据、查询参数或片段")
        self._opener = urllib.request.build_opener(_NoRedirect())
        self.model = model or cfg_model
        if not self.api_key:
            raise RuntimeError(
                "缺少 API 密钥（LLM_PROVIDER=%s，检查环境变量或托管端配置）" % provider)

    @staticmethod
    def active_provider():
        """当前生效后端名，供 /api/info 实算上报，不暴露任何密钥。"""
        return provider_config()[0]

    def models(self, *, timeout=10):
        """快速端点探活：GET /models，比 chat 补全快得多，也不吃生成额度。

        只用于判断「这台主机能不能连到交大端点」，不用于任何分析或路由。
        """
        req = urllib.request.Request(
            self.base_url + "/models",
            headers={"Authorization": f"Bearer {self.api_key}"},
            method="GET",
        )
        with self._opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def chat(self, messages, *, temperature=0.2, max_tokens=1024,
             timeout=60, response_format=None, retries=1):
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format:
            payload["response_format"] = response_format
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        last_err = None
        for attempt in range(retries + 1):
            try:
                with self._opener.open(req, timeout=timeout) as resp:
                    raw = resp.read().decode("utf-8")
                obj = json.loads(raw)
                return obj["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "ignore")
                # 分类只用于上层诊断与诚实文案；原文可能含密钥/账户信息，
                # 这里只保留状态码与脱敏后的短类别，不回显完整报文。
                low = body.lower()
                if e.code in (401, 403):
                    kind = "auth_failed"
                elif e.code == 402 or "insufficient balance" in low or "余额" in body:
                    kind = "insufficient_balance"
                elif e.code == 429 or "rate limit" in low:
                    kind = "rate_limited"
                elif e.code >= 500:
                    kind = "server_error"
                else:
                    kind = "http_%d" % e.code
                raise RuntimeError("%s API HTTP %d [%s]" %
                                   (self.provider.upper(), e.code, kind))
            except Exception as e:  # 超时 / 网络不可达 / DNS
                last_err = e
                # 瞬时网络抖动才重试；鉴权/格式错误直接抛
                if attempt < retries:
                    continue
        raise RuntimeError(f"{self.provider} API 请求失败：{type(last_err).__name__}")

    def chat_json(self, messages, *, temperature=0.0, max_tokens=512,
                  timeout=60, retries=1):
        """强制 JSON 输出（提示词约束 + 解析兜底，不依赖服务端的 json 模式）。"""
        last_err = None
        for attempt in range(retries + 1):
            try:
                content = self.chat(messages, temperature=temperature,
                                    max_tokens=max_tokens, timeout=timeout)
                return _extract_json(content)
            except (ValueError, RuntimeError) as e:
                last_err = e
                # 重试时追加一条强约束
                messages = messages + [{
                    "role": "user",
                    "content": "上一次未返回合法 JSON。请只输出一个 JSON 对象，"
                               "不要任何解释或代码围栏。",
                }]
        raise last_err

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
from contextvars import ContextVar
import os
import urllib.error
import urllib.request

try:
    from openai import (APIConnectionError, APIStatusError, APITimeoutError,
                        AuthenticationError, OpenAI, RateLimitError)
except ImportError:  # Optional legacy runtime; release candidates install openai.
    OpenAI = None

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
                env[k.strip()] = v.strip()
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
        raise ValueError("empty JSON response")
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
    # Repair syntax only for bounded, complete object envelopes.
    if s.startswith("{") and s.endswith("}") and len(s) <= 16000:
        from json_repair import repair_json
        fixed = repair_json(s, return_objects=True)
        if isinstance(fixed, dict) and fixed:
            return fixed
    raise ValueError("invalid JSON response")


class SJTUClient:
    @property
    def last_finish_reason(self):
        return self._finish_reason.get()

    @last_finish_reason.setter
    def last_finish_reason(self, reason):
        self._finish_reason.set(reason)

    def __init__(self, api_key=None, base_url=None, model=None):
        provider, cfg_key, cfg_base, cfg_model = provider_config()
        self.provider = provider
        self.api_key = api_key or cfg_key
        self.base_url = (base_url or cfg_base).rstrip("/")
        self.model = model or cfg_model
        if not self.api_key:
            raise RuntimeError(
                "缺少 API 密钥（LLM_PROVIDER=%s，检查环境变量或托管端配置）" % provider)
        self.client_impl = "openai-sdk" if OpenAI is not None else "urllib-fallback"
        # One provider instance serves concurrent sessions. A different user's
        # completion must not decide whether this answer was truncated.
        self._finish_reason = ContextVar("finish_reason", default=None)
        self._sdk = (OpenAI(api_key=self.api_key, base_url=self.base_url,
                            timeout=60, max_retries=0) if OpenAI is not None else None)

    @staticmethod
    def active_provider():
        """当前生效后端名，供 /api/info 实算上报，不暴露任何密钥。"""
        return provider_config()[0]

    def models(self, *, timeout=10):
        """快速端点探活：GET /models，比 chat 补全快得多，也不吃生成额度。

        只用于判断「这台主机能不能连到交大端点」，不用于任何分析或路由。
        """
        if self._sdk is not None:
            result = self._sdk.with_options(timeout=timeout, max_retries=1).models.list()
            return result.model_dump() if hasattr(result, "model_dump") else dict(result)
        req = urllib.request.Request(
            self.base_url + "/models",
            headers={"Authorization": f"Bearer {self.api_key}"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def chat(self, messages, *, temperature=0.2, max_tokens=1024,
             timeout=60, response_format=None, retries=1, json_task=False):
        self.last_finish_reason = None
        if self._sdk is None:
            return self._chat_urllib(messages, temperature=temperature,
                                     max_tokens=max_tokens, timeout=timeout,
                                     response_format=response_format,
                                     retries=retries, json_task=json_task)
        # The official SDK implements bounded exponential backoff with jitter for
        # 429, 5xx and connection failures. Authentication and schema errors are
        # not retried. One default retry absorbs transient 429/5xx failures
        # without letting three sequential attempts consume the browser budget.
        # LLM_HTTP_RETRIES or an explicit per-call value can raise this floor.
        http_retries = max(int(retries), int(os.environ.get("LLM_HTTP_RETRIES", "1")))
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        if response_format:
            payload["response_format"] = response_format
        extra_body = None
        if (json_task and self.base_url in ("https://api.deepseek.com", "https://api.deepseek.com/v1")
                and self.model in ("deepseek-flash", "deepseek-v4-flash", "deepseek-v4-pro")):
            extra_body = {"thinking": {"type": "disabled"}}
        try:
            response = self._sdk.with_options(
                timeout=timeout, max_retries=http_retries).chat.completions.create(
                    **payload, extra_body=extra_body)
            choice = response.choices[0]
            finish_reason = getattr(choice, "finish_reason", None)
            self.last_finish_reason = finish_reason if isinstance(finish_reason, str) else None
            return choice.message.content
        except AuthenticationError:
            kind, status = "auth_failed", 401
        except RateLimitError:
            kind, status = "rate_limited", 429
        except APITimeoutError:
            raise RuntimeError("%s API timeout [timeout]" % self.provider.upper())
        except APIConnectionError as exc:
            raise RuntimeError("%s API connection failed [%s]" %
                               (self.provider.upper(), type(exc).__name__))
        except APIStatusError as exc:
            status = int(exc.status_code)
            kind = ("insufficient_balance" if status == 402 else
                    "auth_failed" if status in (401, 403) else
                    "server_error" if status >= 500 else "http_%d" % status)
        if status == 402:
            kind = "insufficient_balance"
        raise RuntimeError("%s API HTTP %d [%s]" % (self.provider.upper(), status, kind))

    def _chat_urllib(self, messages, *, temperature=0.2, max_tokens=1024,
                     timeout=60, response_format=None, retries=1, json_task=False):
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if (json_task and self.base_url in ("https://api.deepseek.com", "https://api.deepseek.com/v1")
                and self.model in ("deepseek-flash", "deepseek-v4-flash", "deepseek-v4-pro")):
            payload["thinking"] = {"type": "disabled"}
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
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw = resp.read().decode("utf-8")
                obj = json.loads(raw)
                choice = obj["choices"][0]
                finish_reason = choice.get("finish_reason")
                self.last_finish_reason = finish_reason if isinstance(finish_reason, str) else None
                return choice["message"]["content"]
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
        raise RuntimeError(f"SJTU API 请求失败：{type(last_err).__name__} {last_err}")

    def chat_json(self, messages, *, temperature=0.0, max_tokens=512,
                  timeout=60, retries=1):
        """强制 JSON 输出：优先 response_format，网关不支持则去参数重发（fallback）。

        2026-12-13 R2/2.1：openai 兼容网关对 response_format 的反应有三种——
        忽略 / 400参数错误 / 200但非JSON。第二种会让全站规划器失败，所以
        捕获 400/422 后去掉该参数重发；LLM_STRICT_JSON=0 可整体关闭。
        strict_json_fallback 记入实例属性供 trace 标注。
        """
        import os
        strict = os.environ.get("LLM_STRICT_JSON", "1").strip() != "0"
        self.strict_json_fallback = False
        last_err = None
        for attempt in range(retries + 1):
            used_strict = strict and attempt == 0
            try:
                content = self.chat(messages, temperature=temperature,
                                    max_tokens=max_tokens, timeout=timeout, json_task=True, retries=0,
                                    response_format=({"type": "json_object"}
                                                     if used_strict else None))
                return _extract_json(content)
            except (ValueError, RuntimeError) as e:
                last_err = e
                msg = str(e)
                # 网关明确拒绝 response_format（400/422）→ 记 fallback，本轮立即去参数重发。
                if used_strict and ("HTTP 400" in msg or "HTTP 422" in msg):
                    self.strict_json_fallback = True
                    try:
                        content = self.chat(messages, temperature=temperature,
                                            max_tokens=max_tokens, timeout=timeout, json_task=True, retries=0)
                        return _extract_json(content)
                    except (ValueError, RuntimeError) as e2:
                        last_err = e2
                # 解析失败追加强约束再试
                messages = messages + [{
                    "role": "user",
                    "content": "上一次未返回合法 JSON。请只输出一个 JSON 对象，"
                               "不要任何解释或代码围栏。",
                }]
        raise last_err

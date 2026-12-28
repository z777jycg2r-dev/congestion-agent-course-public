"""OpenAI 兼容大模型客户端，使用官方 SDK、LangChain 和 Pydantic。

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
from pydantic import TypeAdapter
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


_JSON_OBJECT = TypeAdapter(dict[str, object])


def _extract_json(text, schema=None):
    """Accept one complete object, never repair partial commands."""
    if isinstance(text, str):
        text = text.strip()
        if text.startswith(("```json\n", "```\n")) and text.endswith("\n```"):
            text = text.partition("\n")[2][:-4]
    value = _JSON_OBJECT.validate_json(text, strict=True, experimental_allow_partial=False)
    # Untyped JSON values can include NaN or overflow to infinity (e.g. 1e999).
    # Check before a schema can discard fields or coerce their values.
    json.dumps(value, allow_nan=False)
    if schema is not None:
        return schema.model_validate(value, strict=True).model_dump(mode="json")
    return value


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

        self._typed = None
        if (self._sdk is not None and provider == "deepseek"
                and self.base_url in ("https://api.deepseek.com", "https://api.deepseek.com/v1")
                and self.model in ("deepseek-flash", "deepseek-v4-flash", "deepseek-v4-pro")):
            from langchain_deepseek import ChatDeepSeek
            # Share the existing SDK pool, including request telemetry. Only
            # small, total schemas go to the official strict endpoint.
            beta = "https://api.deepseek.com/beta"
            self._typed = ChatDeepSeek(
                model=self.model, api_key=self.api_key, api_base=beta,
                client=self._sdk.with_options(base_url=beta, max_retries=0).chat.completions,
                max_retries=0, extra_body={"thinking": {"type": "disabled"}},
            )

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
             timeout=60, response_format=None, retries=1, json_task=False, schema=None):
        self.last_finish_reason = None
        require_stop = json_task or response_format is not None or schema is not None
        if self._sdk is None:
            content = self._chat_urllib(messages, temperature=temperature,
                                        max_tokens=max_tokens, timeout=timeout,
                                        response_format=response_format,
                                        retries=retries, json_task=json_task)
            if require_stop and self.last_finish_reason != "stop":
                raise ValueError("incomplete model response")
            return content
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
            if schema is not None and self._typed is not None:
                result = self._typed.with_structured_output(
                    schema, method="function_calling", strict=True, include_raw=True,
                    max_tokens=max_tokens, temperature=temperature, timeout=timeout,
                ).invoke(messages)
                raw = result["raw"]
                self.last_finish_reason = raw.response_metadata.get("finish_reason")
                if (self.last_finish_reason != "tool_calls" or len(raw.tool_calls) != 1
                        or raw.invalid_tool_calls or result.get("parsing_error") is not None
                        or result["parsed"] is None):
                    raise ValueError("incomplete structured selection")
                # model_dump_json would silently encode non-finite floats as null.
                return json.dumps(result["parsed"].model_dump(mode="json"), allow_nan=False,
                                  ensure_ascii=False, separators=(",", ":"))
            response = self._sdk.with_options(
                timeout=timeout, max_retries=http_retries).chat.completions.create(
                    **payload, extra_body=extra_body)
            if not response.choices or not response.choices[0].message:
                raise ValueError("empty provider response")
            choice = response.choices[0]
            finish_reason = getattr(choice, "finish_reason", None)
            self.last_finish_reason = finish_reason if isinstance(finish_reason, str) else None
            if require_stop and self.last_finish_reason != "stop":
                raise ValueError("incomplete model response")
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
                  timeout=60, retries=1, schema=None):
        """Network retries belong to the SDK. Semantic repair belongs to the graph."""
        self.strict_json_fallback = False
        strict = os.environ.get("LLM_STRICT_JSON", "1").strip() != "0"
        if strict and not any(m.get("role") == "system" and "json" in str(m.get("content", "")).casefold()
                              for m in messages):
            messages = [{"role":"system", "content":"Return only a JSON object."}, *messages]
        args = dict(temperature=temperature, max_tokens=max_tokens,
                    timeout=timeout, json_task=True, retries=retries)
        allowed = ("stop", "tool_calls") if schema is not None else ("stop",)
        try:
            content = self.chat(messages, **args, schema=schema,
                                response_format={"type":"json_object"} if strict else None)
        except RuntimeError as exc:
            if not strict or not any(code in str(exc) for code in ("HTTP 400", "HTTP 422")):
                raise
            self.strict_json_fallback = True
            allowed = ("stop",)
            content = self.chat(messages, **args)
        # Replay replaces chat() and publishes the recorded finish separately.
        # An explicit null is a failed completion, even with a complete object.
        finish = self._finish_reason.get(...)
        if finish is not ... and finish not in allowed:
            raise ValueError("incomplete model response")
        # Only the wire format may fall back. Keep the caller's local contract.
        return _extract_json(content, schema=schema)

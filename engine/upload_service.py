"""Single-worker CSV registry shared by the HTTP and WSGI entry points."""

import csv
import secrets
from datetime import datetime
from io import TextIOWrapper
from threading import Lock
from time import monotonic
from uuid import uuid4

from cachetools import TTLCache
from pydantic import FiniteFloat, TypeAdapter
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge
from werkzeug.formparser import parse_form_data

from engine.agent import TrafficAgent
from engine.schema import CongestionRecord, Dataset
from engine.time_utils import to_shanghai

FILE_LIMIT = 10 * 1024 * 1024
BODY_LIMIT = FILE_LIMIT + 65536
REQUIRED = ("road_id", "road_name", "timestamp", "congestion_index")
_finite_float = TypeAdapter(FiniteFloat)
_agents = TTLCache(maxsize=5, ttl=30 * 60, timer=lambda: monotonic())
# Compatibility lookup only. Admission and authentication use _agents.
GLOBAL_DATASETS = TTLCache(maxsize=_agents.maxsize, ttl=_agents.ttl, timer=_agents.timer)
_pending = set()
_lock = Lock()


class UploadError(Exception):
    def __init__(self, status, message, report=None):
        super().__init__(message)
        self.status = status
        self.payload = {"error": message}
        if report is not None:
            self.payload["report"] = report


def expire():
    with _lock, _agents.timer as now:
        _agents.expire(now)
        GLOBAL_DATASETS.expire(now)


def resolve(dataset_id, token):
    with _lock, _agents.timer as now:
        _agents.expire(now)
        GLOBAL_DATASETS.expire(now)
        entry = _agents.get(dataset_id) if isinstance(dataset_id, str) else None
        if (
            not entry
            or not token
            or not secrets.compare_digest(entry[0], token.encode())
        ):
            raise UploadError(
                404, "上传数据集已失效或不可访问，请重新上传或切回默认数据。"
            )
        return entry[1]


def record(columns, cells):
    if len(columns) != len(cells):
        raise ValueError("数据列数与表头不一致")
    row = {name: value.strip() or None for name, value in zip(columns, cells)}
    for key in REQUIRED:
        if row[key] is None:
            raise ValueError(f"{key} 为空")
    try:
        stamp = row["timestamp"].removesuffix("Z") + (
            "+00:00" if row["timestamp"].endswith("Z") else ""
        )
        stamp = to_shanghai(datetime.fromisoformat(stamp))
    except (ValueError, OverflowError):
        raise ValueError("timestamp 格式无效") from None
    for key in ("congestion_index", "speed", "congestion_mileage"):
        if row.get(key) is not None:
            try:
                # Preserve float()'s CSV syntax, including Unicode decimal digits.
                row[key] = _finite_float.validate_python(float(row[key]))
            except ValueError:
                raise ValueError(f"{key} 需要有限数值") from None
    return CongestionRecord(
        row["road_id"],
        row["road_name"],
        stamp,
        row["congestion_index"],
        row.get("speed"),
        row.get("congestion_mileage"),
    )


def clean(stream, dataset_id):
    records, errors = [], []
    with TextIOWrapper(stream, encoding="utf-8-sig", newline="") as text:
        reader = csv.reader(text, strict=True)
        try:
            columns = [name.strip() for name in next(reader, [])]
            missing = set(REQUIRED).difference(columns)
            if missing:
                raise UploadError(422, "缺少必填列：" + ", ".join(sorted(missing)))
            if "" in columns or len(set(columns)) != len(columns):
                raise UploadError(422, "表头有重复或空列名")
            while True:
                line = reader.line_num + 1
                cells = next(reader, None)
                if cells is None:
                    break
                if len(records) + len(errors) >= 100000:
                    raise UploadError(413, "单次上传最多 100000 条记录")
                try:
                    records.append(record(columns, cells))
                except ValueError as exc:
                    errors.append({"line": line, "reason": str(exc)})
        except (UnicodeError, csv.Error):
            raise UploadError(
                422, f"第 {reader.line_num} 行附近的 CSV 结构或 UTF-8 编码无效"
            ) from None
    report = {
        "rows_read": len(records) + len(errors),
        "rows_accepted": len(records),
        "rows_dropped": len(errors),
        "errors": errors,
    }
    if not records:
        raise UploadError(422, "没有有效记录", report)
    ds = Dataset(
        city="上传数据",
        source="uploaded_csv",
        version=dataset_id,
        cutoff=max(r.timestamp for r in records),
        slot_minutes=15,
        records=records,
    )
    return ds, report


def receive(headers, stream):
    if headers.get("Sec-Fetch-Site") == "cross-site":
        raise UploadError(403, "请在本站页面上传")
    if headers.get("Transfer-Encoding"):
        raise UploadError(400, "请提供确定的请求长度")
    raw = headers.get("Content-Length", "")
    if not raw or not raw.isascii() or not raw.isdigit():
        raise UploadError(411, "需要有效的 Content-Length")
    if len(raw) > 12 or int(raw) > BODY_LIMIT:
        raise UploadError(413, "CSV 上限为 10 MiB")
    kind = headers.get("Content-Type", "")
    if kind.partition(";")[0].lower().strip() != "multipart/form-data":
        raise UploadError(415, "需要 multipart/form-data")
    dataset_id = uuid4().hex
    with _lock:
        # len() expires old entries. Reserve before parsing to avoid LRU eviction.
        if len(_agents) + len(_pending) >= _agents.maxsize:
            raise UploadError(
                429, "当前活跃数据集已达上限，请稍后重试。临时数据集 30 分钟后失效。"
            )
        _pending.add(dataset_id)
    try:
        environ = {
            "REQUEST_METHOD": "POST",
            "wsgi.input": stream,
            "CONTENT_LENGTH": raw,
            "CONTENT_TYPE": kind,
        }
        try:
            _, form, files = parse_form_data(
                environ, max_form_parts=1, silent=False, max_content_length=BODY_LIMIT
            )
        except RequestEntityTooLarge:
            raise UploadError(413, "请求过大或包含多个字段") from None
        except (ValueError, BadRequest):
            raise UploadError(400, "multipart 请求不完整") from None
        try:
            upload = files.get("file")
            if (
                form
                or upload is None
                or not (upload.filename or "").lower().endswith(".csv")
            ):
                raise UploadError(422, "请在 file 字段上传 CSV")
            if upload.stream.seek(0, 2) > FILE_LIMIT:
                raise UploadError(413, "CSV 上限为 10 MiB")
            upload.stream.seek(0)
            dataset, report = clean(upload.stream, dataset_id)
        finally:
            for _, item in files.items(multi=True):
                item.close()
        token = secrets.token_urlsafe(32)
        agent = TrafficAgent(dataset, llm=None)
        # Keep uploaded records and their conversation out of the shared session store.
        from engine.session_store import SessionStore

        agent._session_store = SessionStore(enabled=False)
        with _lock, _agents.timer:
            _agents[dataset_id] = (token.encode(), agent)
            GLOBAL_DATASETS[dataset_id] = dataset
            _pending.remove(dataset_id)
        return {"dataset_id": dataset_id, "access_token": token, "report": report}
    finally:
        with _lock:
            _pending.discard(dataset_id)


def summary(agent, lang):
    """A local-only coverage card. No external calls or default dataset fallback."""
    records = agent.ds.records
    first = min(r.timestamp for r in records).isoformat()
    last = agent.ds.cutoff.isoformat()
    count = len(records)
    avg = sum(r.congestion_index for r in records) / count
    label = {
        "zh": "上传数据仅支持本地概览 · 记录数 / 平均拥堵指数",
        "vi": "Tổng quan cục bộ · Số dòng / Chỉ số ùn tắc trung bình",
        "en": "Local overview only · Rows / Mean congestion index",
    }.get(lang or "zh")
    return dict(
        answer=f"{label} · {count} / {avg:.3f}\n{first} — {last}",
        via="uploaded_csv",
        tool="csv_summary",
        actions=[],
        result=dict(kind="csv_summary", start=first, end=last, count=count, mean=avg),
    )

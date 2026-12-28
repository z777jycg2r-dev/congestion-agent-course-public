"""Local-only regression recorder for synthetic WSGI sessions.

The application never imports this module. No production endpoint for recording
or restoring state. Keep files private: they contain synthetic requests and model
outputs. No credentials, transport headers, system prompts or SDK objects stored.
"""

from contextvars import ContextVar
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import uuid

_ACTIVE = ContextVar("replay_turn", default=None)


def digest(value):
    return sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def normalized(value, bindings):
    """Alias only handles we saw the server issue, retaining cross-turn identity."""
    if isinstance(value, dict):
        return {
            k: normalized(v, bindings)
            for k, v in value.items()
            if k not in ("action_id", "timestamp")
        }
    if isinstance(value, list):
        return [normalized(v, bindings) for v in value]
    if isinstance(value, str):
        return bindings.get(value, value)
    return value


def signature(response, bindings=None):
    """Compare effects, not random IDs, timestamps or latency."""
    bindings = {} if bindings is None else bindings
    rid = response.get("result_id")
    if rid:
        bindings.setdefault(rid, "card#" + str(len(bindings)))
    response = normalized(response, bindings)
    trace = response.get("trace") or {}
    data = response.get("result") or {}
    ctx = data.get("road_context") or data.get("scope") or {}
    effects = digest(response.get("actions") or [])
    return {
        "judged": trace.get("model_judged"),
        "fault": trace.get("fault_type"),
        "source": trace.get("source_result_id"),
        "bound": response.get("result_id"),
        "parent": data.get("parents"),
        "path": trace.get("graph_nodes"),
        "decision": trace.get("decision"),
        "revision": trace.get("base_revision"),
        "intent": (trace.get("intent_plan") or {}).get("intent_type"),
        "plan": digest(trace.get("intent_plan")),
        "query": trace.get("query_executed"),
        "tool": response.get("tool"),
        "kind": data.get("kind"),
        "scope": digest(ctx),
        "facts": digest(
            {
                k: data.get(k)
                for k in (
                    "date",
                    "date_from",
                    "date_to",
                    "hours_filter",
                    "sensor_id",
                    "metric",
                    "mean_mph",
                    "mean",
                    "pairs",
                    "n_valid",
                    "speed",
                    "derived",
                    "selected",
                    "ranking",
                    "ranked_days",
                    "sample",
                )
            }
        ),
        "items": digest(data.get("items")),
        "charts": [
            (x.get("kind"), digest(x.get("summary")))
            for x in response.get("visualizations") or []
        ],
        "effects": effects,
        "composition": trace.get("composition"),
        "answer": digest(response.get("answer")),
    }


def caller():
    frame = sys._getframe(2)
    while frame and frame.f_globals.get("__name__") in ("engine.llm_client", __name__):
        frame = frame.f_back
    return (
        frame.f_globals.get("__name__", "") + "." + frame.f_code.co_name
        if frame
        else "unknown"
    )


def recording(app, client, folder, build):
    """Wrap a *local* WSGI test server. Each request has an isolated call log."""
    from threading import Lock

    root = Path(folder)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    live = client.chat
    lock = Lock()

    def capture(messages, **kw):
        calls = _ACTIVE.get()
        if calls is None:
            raise RuntimeError("model requested outside test scope")
        entry = {"at": caller(), "json": bool(kw.get("json_task"))}
        calls.append(entry)
        try:
            value = live(messages, **kw)
            entry.update(value=value, finish=client.last_finish_reason)
            return value
        except Exception as exc:
            tag = re.search(r"\[([a-z_]{2,40})\]", str(exc))
            entry["fault"] = tag[1] if tag else type(exc).__name__
            code = re.search(r"HTTP (400|422)", str(exc))
            if code:
                entry["status"] = code[0]
            raise

    handles = {}
    client.chat = capture

    def wrapped(env, start):
        if env.get("PATH_INFO") != "/api/ask" or env.get("REQUEST_METHOD") != "POST":
            return app(env, start)
        n = int(env.get("CONTENT_LENGTH") or 0)
        if not 0 < n <= 65536:
            start("400 Bad Request", [])
            return [b"{}"]
        body = env["wsgi.input"].read(n)
        env["wsgi.input"] = io.BytesIO(body)
        req = json.loads(body)
        if 'q' not in req:
            # Non-conversational clicks are outside a text replay.
            return app(env, start)
        sid = req.get("session_id")
        if not sid or req.get("attachments"):
            start("400 Bad Request", [])
            return [b"{}"]
        calls = []
        token = _ACTIVE.set(calls)
        try:
            parts = list(app(env, start))
            result = json.loads(b"".join(parts))
            bindings = handles.setdefault(digest(sid), {})
            entry = {
                "build": build,
                "q": req["q"],
                "lang": req.get("lang"),
                "lang_mode": req.get("lang_mode"),
                "context": normalized(req.get("context"), bindings),
                "road_search": req.get("road_search", {}),
                "calls": calls,
                "expected": signature(result, bindings),
            }
            with lock:
                filename = root / (digest(sid) + ".jsonl")
                with filename.open("a", encoding="utf8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            return parts
        finally:
            _ACTIVE.reset(token)

    return wrapped


class Tape:
    """A missing/different call never falls through to a live model."""

    def __init__(self, client):
        self.client = client
        self.calls = []
        self.error = None

    def chat(self, messages, **kw):
        where = caller()
        if (
            not self.calls
            or self.calls[0]["at"] != where
            or self.calls[0]["json"] != bool(kw.get("json_task"))
        ):
            self.error = "unexpected call " + where
            raise RuntimeError(self.error)
        row = self.calls.pop(0)
        if "fault" in row:
            raise RuntimeError(
                row.get("status", "recorded model failure") + " [" + row["fault"] + "]"
            )
        self.client.last_finish_reason = row["finish"]
        return row["value"]


def playback(app, client, path, build, allow_change=False):
    """Rebuild a fresh session in order, rebinding every generated card handle."""
    from werkzeug.test import Client

    http = Client(app)
    sid = uuid.uuid4().hex
    tape = Tape(client)
    client.chat = tape.chat
    bindings = {}
    count = 0
    for count, line in enumerate(path.read_text().splitlines(), 1):
        row = json.loads(line)
        if row["build"] != build and not allow_change:
            raise ValueError("build mismatch")
        tape.calls = list(row["calls"])
        body = {k: row[k] for k in ("q", "lang", "lang_mode")}
        body.update(
            session_id=sid,
            context=normalized(row["context"], {v: k for k, v in bindings.items()}),
            road_search=row["road_search"],
            attachments=[],
        )
        reply = http.post("/api/ask", json=body)
        if reply.status_code != 200:
            return count, ["http " + str(reply.status_code)]
        d = reply.get_json()
        actual = json.loads(json.dumps(signature(d, bindings)))
        mismatch = [k for k, v in actual.items() if row["expected"].get(k) != v]
        if tape.calls or tape.error:
            mismatch.append(tape.error or "unconsumed model calls")
        if mismatch:
            return count, mismatch
    return count, [] if count else ["empty"]


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--compare-build", action="store_true")
    parser.add_argument(
        "--manifest", type=Path, help="collector manifest with matching queue"
    )
    parser.add_argument("--queue", type=Path)
    args = parser.parse_args()
    files = sorted(args.directory.glob("*.jsonl"))
    if bool(args.manifest) != bool(args.queue):
        parser.error("--manifest and --queue must be supplied together")
    if args.manifest:
        manifest = json.loads(args.manifest.read_text())
        if sha256(args.queue.read_bytes()).hexdigest() != manifest["queue_sha256"]:
            parser.error("changed queue")
        groups = {}
        for line in args.queue.read_text().splitlines():
            i, mode, q = line.split("|", 2)
            groups.setdefault(i[0], []).append(q)
        if set(groups) != set(manifest["sessions"]):
            parser.error("incomplete manifest")
        files = []
        for g, questions in groups.items():
            path = args.directory / (digest(manifest["sessions"][g]) + ".jsonl")
            if (
                not path.is_file()
                or [json.loads(line)["q"] for line in path.read_text().splitlines()]
                != questions
            ):
                parser.error("incomplete or reordered group " + g)
            files.append(path)
    else:
        print("Diagnostic subset only. Suite completeness not checked.")
    if not files:
        parser.error("no recordings")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(
            SJTU_LLM="0", SESSION_DB=tmp + "/test.sqlite", LLM_PROVIDER="deepseek"
        )
        import wsgi_app as w
        from engine.llm_client import SJTUClient

        client = SJTUClient(
            api_key="offline", base_url="http://127.0.0.1:1", model="deepseek-flash"
        )
        client._sdk = None
        w._agent.llm = w.web.Handler.llm = client
        w._agent.runtime.update(llm=True, model=client.model)
        build = w.web._code_build()
        total = failed = 0
        for i, path in enumerate(files):
            count, errors = playback(
                w.application, client, path, build, args.compare_build
            )
            print(i + 1, count, errors or "MATCH", flush=True)
            total += count
            failed += bool(errors)
        print("turns", total, "sessions", len(files), "diverged", failed)
        return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())

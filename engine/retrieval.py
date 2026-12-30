"""Local LSA vectors + FTS5. Re-rank by title/alias overlap, abstain on weak matches."""

from functools import lru_cache
from pathlib import Path
import hashlib
import json
import re
from itertools import filterfalse
import unicodedata
import numpy as np
from engine import evidence

INDEX = Path(__file__).resolve().parents[1] / "data/topic_vectors.npz"
STOP = set(
    "什么 什么叫 么叫 这个 车辆 数据 什么是 怎么 为什么 哪个 什么是 如何 可以 能否 介绍 解释 一下 意思 我想 知道 这个 这些 那个 是否 这条 请问 the what why how does are that for this is and can you các của là thế nào".split()
)


def tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    for word in re.findall(r"[\u3400-\u9fff]+|[^\W_\u3400-\u9fff]+", text):
        if "\u3400" <= word[0] <= "\u9fff":
            for n in (2, 3):
                for i in range(len(word) - n + 1):
                    part = word[i : i + n]
                    if part not in STOP:
                        yield part
        elif len(word) > 1 and word not in STOP:
            yield from dict.fromkeys((word, "".join(filterfalse(unicodedata.combining, unicodedata.normalize("NFKD", word)))))


def digest(notes):
    return hashlib.sha256(
        json.dumps(notes, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def fields(note):
    return note["terms"] + " " + " ".join(row[0] for row in note["i18n"].values())


# Query-side concept names. The indexed fields also contain context words
# (congestion, peak hours, control, evidence, etc.) that do not name a method.
# Keep multiword aliases intact and independent of the offline index digest.
_ALIASES = {
    "ramp": (
        r"匝道(?:控制|调控|限流|计量|汇入|合流|调节|管控|流量控制)|ramp (?:metering|control|merge|management)|"
        r"(?:điều khiển|điều tiết|kiểm soát) (?:đường dẫn|đường nhánh|lối vào|dốc vào|"
        r"(?:dòng )?xe vào (?:đường cao tốc|tuyến chính))|nhập làn"
    ),
    "timing": (
        r"(?:信号灯?|红绿灯|固定|感应)?配时|红绿灯|绿灯时长|延长绿灯|"
        r"(?:signal|traffic light) timing|green time|thời gian đèn(?: xanh| tín hiệu)?|"
        r"thời lượng đèn|phối thời gian tín hiệu|chu kỳ đèn"
    ),
    "signals": r"感应信号|相位延长|actuated signal|phase extension|pha tín hiệu cảm ứng",
    "detectors": r"感应控制|线圈检测器|induction loop|vòng cảm ứng",
    "bottleneck": r"瓶颈|堵点|bottlenecks?|nút thắt",
    "incident": r"事故|车祸|撞车|追尾|crash(?:es)?|accidents?|traffic incident|tai nạn",
    "speed": r"小时均速|均速|平均(?:车速|速度)|(?:average|mean) speed|tốc độ trung bình",
    "pooled": (
        r"日均(?:速度|车速|速)|(?:全网|加权)均速|整条路的?平均(?:速度|车速)|"
        r"daily (?:average|mean) speed|(?:weighted|pooled) (?:mean |average )?speed|tốc độ trung bình ngày"
    ),
    "weeks": (
        r"周度恶化|周环比|绝对拥堵|weekly deterioration|absolute congestion|"
        r"suy giảm theo tuần|ùn tắc tuyệt đối"
    ),
    "threshold": r"拥堵阈值|拥堵标准|算拥堵|congestion threshold|ngưỡng ùn tắc",
    "forecast_metrics": r"预测误差|回测|mae|rmse|mape|forecast (?:evaluation|error)|đánh giá dự báo",
    "delay": r"拥堵延误|交通延误|(?:traffic|congestion) delay|độ trễ",
    "flow": r"交通流量|车流量|交通密度|traffic (?:flow|density)|lưu lượng xe|mật độ xe",
    "vmt": r"vmt|vht|车辆行驶里程|vehicle (?:miles|hours) traveled",
    "graphwave": r"graph ?wavenet|自适应邻接|图波形网络|adaptive adjacency",
    "dcrnn": r"dcrnn|扩散卷积|diffusion convolution",
    "saits": r"saits|自注意力插补",
}
_TOPICS = {
    key: re.compile(r"(?<![a-z0-9])(?:" + pattern + r")(?![a-z0-9])")
    for key, pattern in _ALIASES.items()
}


def named_topics(q):
    """Only literal mentions can supply the two sides of a comparison."""
    q = re.sub(r"[\s‐‑–-]+", " ", unicodedata.normalize("NFKC", q).casefold())
    matches = [(m, key) for key, pat in _TOPICS.items() for m in pat.finditer(q)]
    # E.g. “daily mean speed” names the pooled metric, not two different metrics.
    return {
        key: m[0] for m, key in matches
        if not any(other.start() <= m.start() and m.end() <= other.end()
                   and other.span() != m.span() for other, _ in matches)
    }


@lru_cache(maxsize=1)
def load():
    with np.load(INDEX, allow_pickle=False) as data:
        return (
            {term: i for i, term in enumerate(data["vocab"].tolist())},
            data["idf"],
            data["basis"],
            data["vectors"],
            data["keys"].tolist(),
            str(data["digest"]),
        )


def rank(q, notes):
    if not q.strip():
        return []
    q = unicodedata.normalize("NFC", q)[:420]
    topics = named_topics(q)
    if not topics:
        q = expand(q)
    q = re.sub(
        r"什么是|什么叫|如何|请问|是什么意思|是什么|怎么|为什么|是不是|\b(?:why|what|how|is|does)\b",
        " ",
        q,
        flags=re.I,
    )
    try:
        vocab, idf, basis, vectors, keys, signature = load()
    except (OSError, ValueError, KeyError):
        signature = None
    if digest(notes) != signature:
        # A missing or outdated vector index must not disable the data tools.
        # Only an explicit named concept can be cited in this degraded mode.
        return [{"key": k, "topic": phrase, "score": 1.0, "cosine": None,
                 "bm25_rank": None, "matched": [phrase], "mode":"exact-topic"}
                for k, phrase in topics.items() if k in notes]
    raw = set(tokens(q[:512]))
    known = sorted(t for t in raw if t in vocab)
    if not known and not topics:
        return []
    indices = [vocab[t] for t in known]
    weight = sum(float(idf[i]) for i in indices)
    vec = idf[indices] @ basis[indices]
    sims = vectors @ (vec / max(float(np.linalg.norm(vec)), 1e-9))
    lexical = evidence.search("note", q[:512])[:8]
    semantic = [keys[i] for i in np.argsort(-sims)[:8] if sims[i] > 0.10]
    ranked = []
    for key in sorted(set(lexical + semantic).union(topics)):
        field = set(tokens(fields(notes[key])))
        overlap = sorted(field & raw)
        sim = float(sims[keys.index(key)])
        if key not in topics and not overlap and (len(known) < 2 or sim < 0.48 or key not in lexical):
            continue
        # Reciprocal rank fusion with an explicit, inspectable second pass.
        rrf = sum(
            1 / (10 + seq.index(key)) for seq in (semantic, lexical) if key in seq
        )
        coverage = sum(float(idf[vocab[t]]) for t in overlap if t in vocab) / (weight or 1)
        score = rrf + 0.32 * max(sim, 0) + 0.48 * coverage
        if topics:
            # Exact phrase dominates context. Use hybrid relevance within a tier.
            score = 0.55 * (key in topics) + 0.45 * score
        ranked.append(
            dict(
                key=key,
                topic=topics.get(key),
                score=round(score, 4),
                cosine=round(sim, 4),
                bm25_rank=lexical.index(key) + 1 if key in lexical else None,
                matched=overlap[:10],
            )
        )
    return sorted(ranked, key=lambda x: (-x["score"], x["key"]))


def expand(q):
    """Normalize domain paraphrases without adding made-up event evidence."""
    rules = [
        (r"多少个传感器|how many sensors|多少天的数据", "日期 覆盖范围 全量 抽样"),
        (r"下班|通勤|反复拥堵|经常堵|高峰.*堵|天天堵", "早高峰 周期性 反复拥堵"),
        (
            r"(?:什么是|什么叫)(?:交通)?拥堵|(?:交通)?拥堵是什么|what is traffic congestion",
            "拥堵定义 堵车含义 道路拥挤",
        ),
        (r"(?:日均|整条路|全网均速|加权|权重|平均.*不同)", "加权均速 权重 逐小时曲线"),
        (
            r"(?:速度|均速|车速).*(?:怎么算|怎么计算|如何计算|依据)",
            "小时均速 有效样本 读数",
        ),
        (r"灰点|灰色|红圈|圆圈", "单日地图 灰点 红圈"),
        (r"^pems是什么|what is pems", "加州公路性能监测系统 监测站"),
        (r"瓶颈|bottleneck|nút thắt", "瓶颈识别 站距 堵点"),
        (r"阈值|几迈算堵", "拥堵标准 阈值"),
        (r"插补|补值|填补", "回归估计值 填补 缺失数据 插值"),
        (
            r"车祸|撞车|出(?:了)?事故|追尾|crash|accident|tai nạn",
            "交通事故 核实事故 crash",
        ),
        (
            r"诱因|成因|为什么.*(?:慢|堵|降|不动|不快|塞车)|为啥.*(?:慢|堵)|原因|why.*(?:slow|congest)|vì sao.*(?:chậm|kẹt)",
            "拥堵成因 车速骤降 slowdown",
        ),
        (
            r"车速为零|速度为零|零值|读数为零|零速度|没数据|没有数据|没报数|zero speed",
            "零值 缺测 样本",
        ),
        (r"graph\s*wave\s*net|自适应邻接", "graphwavenet adaptive adjacency"),
        (r"dcrnn", "扩散卷积 diffusion convolution"),
    ]
    for pattern, extra in rules:
        if re.search(pattern, q, re.I):
            return q + " " + extra
    return q

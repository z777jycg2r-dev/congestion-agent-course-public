"""Local LSA vectors + FTS5. Re-rank by title/alias overlap, abstain on weak matches."""

from functools import lru_cache
from pathlib import Path
import hashlib
import json
import re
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
            yield word


def digest(notes):
    return hashlib.sha256(
        json.dumps(notes, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def fields(note):
    return note["terms"] + " " + " ".join(row[0] for row in note["i18n"].values())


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
    q = expand(q[:420])
    q = re.sub(
        r"什么是|什么叫|如何|请问|是什么意思|是什么|怎么|为什么|是不是|\b(?:why|what|how|is|does)\b",
        " ",
        q,
        flags=re.I,
    )
    vocab, idf, basis, vectors, keys, signature = load()
    if digest(notes) != signature:
        raise ValueError("Run build_knowledge.py after updating knowledge notes")
    raw = set(tokens(q[:512]))
    known = sorted(t for t in raw if t in vocab)
    if not known:
        return []
    indices = [vocab[t] for t in known]
    vec = idf[indices] @ basis[indices]
    sims = vectors @ (vec / max(float(np.linalg.norm(vec)), 1e-9))
    lexical = evidence.search("note", q[:512])[:8]
    semantic = [keys[i] for i in np.argsort(-sims)[:8] if sims[i] > 0.10]
    ranked = []
    for key in sorted(set(lexical + semantic)):
        field = set(tokens(fields(notes[key])))
        overlap = sorted(field & raw)
        sim = float(sims[keys.index(key)])
        if not overlap and (len(known) < 2 or sim < 0.48 or key not in lexical):
            continue
        # Reciprocal rank fusion with an explicit, inspectable second pass.
        rrf = sum(
            1 / (10 + seq.index(key)) for seq in (semantic, lexical) if key in seq
        )
        coverage = sum(float(idf[vocab[t]]) for t in overlap if t in vocab) / sum(
            float(idf[i]) for i in indices
        )
        score = rrf + 0.32 * max(sim, 0) + 0.48 * coverage
        ranked.append(
            dict(
                key=key,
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
        (r"下班|通勤|缓解|反复拥堵|经常堵|高峰.*堵|天天堵", "早高峰 周期性 反复拥堵"),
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

"""②层智能体 · 命令行入口。

用法：
  python agent_cli.py --data synthetic            # 合成数据（默认，无需外部文件）
  python agent_cli.py --data metr-la              # METR-LA 真实数据（data/METR-LA.h5）
  python agent_cli.py --data pems-bay             # PEMS-BAY 对照数据（data/PEMS-BAY.h5）
  python agent_cli.py --data csv 路径.csv --city 某市
  python agent_cli.py --data metr-la --ask "哪条路这周恶化最严重？"
  python agent_cli.py --data metr-la --no-llm     # 强制确定性兜底（不调大模型）

交互模式（不带 --ask）：连续输入问题，输入 exit/quit 退出。
单条模式（带 --ask）：直接返回一次回答。
"""

import argparse
import sys
from datetime import datetime, timezone, timedelta as _td

from engine.synthetic import generate
from engine.adapters import from_csv, from_metr_la, from_pems_bay
from engine.llm_client import SJTUClient
from engine.agent import TrafficAgent


def build_dataset(args):
    if args.data == "synthetic":
        cutoff = datetime.strptime(args.cutoff, "%Y-%m-%d").replace(
            tzinfo=timezone(_td(hours=8)))
        ds = generate(cutoff, slot_minutes=args.slot, seed=args.seed)
        return ds
    if args.data == "metr-la":
        path = args.metr_la or "data/METR-LA.h5"
        ds = from_metr_la(path)
        return ds
    if args.data == "pems-bay":
        path = args.pems_bay or "data/PEMS-BAY.h5"
        ds = from_pems_bay(path)
        return ds
    if args.data == "csv":
        if not args.csv:
            raise SystemExit("--data csv 需要 --csv 路径")
        cutoff = (datetime.strptime(args.cutoff, "%Y-%m-%d").replace(
            tzinfo=timezone(_td(hours=8))) if args.cutoff else None)
        ds = from_csv(args.csv, city=args.city or "自定义",
                      source="CSV", version=args.version or "csv-v1",
                      cutoff=cutoff, slot_minutes=args.slot)
        return ds
    raise SystemExit(f"未知 --data：{args.data}")


def main():
    ap = argparse.ArgumentParser(description="交通拥堵研判智能体 CLI")
    ap.add_argument("--data", choices=["synthetic", "metr-la", "pems-bay", "csv"],
                    default="synthetic")
    ap.add_argument("--csv", help="CSV 路径（--data csv 时必填）")
    ap.add_argument("--city", help="城市名（CSV 模式显示用）")
    ap.add_argument("--metr-la", help="METR-LA h5 路径（默认 data/METR-LA.h5）")
    ap.add_argument("--pems-bay", help="PEMS-BAY h5 路径（默认 data/PEMS-BAY.h5）")
    ap.add_argument("--cutoff", default="2026-11-06", help="截止日 YYYY-MM-DD")
    ap.add_argument("--slot", type=int, default=15, help="时间槽粒度（分钟）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--version", help="CSV 数据版本标签")
    ap.add_argument("--no-llm", action="store_true", help="不调大模型，走确定性兜底")
    ap.add_argument("--ask", help="单条问题（不进入交互）")
    ap.add_argument("--model", help="覆盖模型名（默认读 .env 的 SJTU_MODEL）")
    args = ap.parse_args()

    ds = build_dataset(args)
    llm = None
    if not args.no_llm:
        try:
            llm = SJTUClient(model=args.model)
        except RuntimeError as e:
            print(f"[警告] 大模型不可用，降级为确定性兜底：{e}", file=sys.stderr)
    agent = TrafficAgent(ds, llm=llm)

    print("=" * 64)
    print("交通拥堵研判智能体（②层调度 + ①层分析引擎）")
    print("=" * 64)
    print(agent.describe_data())
    print(f"大模型：{'启用(' + (args.model or 'deepseek-chat') + ')' if llm else '禁用（确定性兜底）'}")
    print("=" * 64)

    if args.ask:
        out = agent.answer(args.ask)
        print(f"\n[问题] {args.ask}")
        print(f"[路由] {out['tool']}  via={out['via']}")
        print("-" * 64)
        print(out["answer"])
        return

    print("交互模式：直接输入问题；exit/quit 退出。\n")
    while True:
        try:
            q = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            break
        if not q:
            continue
        if q.lower() in ("exit", "quit", "q"):
            print("再见。")
            break
        out = agent.answer(q)
        print(f"\n[路由] {out['tool']}  via={out['via']}")
        print("-" * 64)
        print(out["answer"])
        print()


if __name__ == "__main__":
    main()

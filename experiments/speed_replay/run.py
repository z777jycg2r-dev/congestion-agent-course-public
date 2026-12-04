"""Offline METR-LA replay. From the repository root, run python experiments/speed_replay/run.py."""
import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from engine.schema import INDEX_BANDS

STEPS = np.array([3, 6, 12])
HISTORY = 12
SEED = 42
LEAF_SIZES = (5, 30)
CUTS = ["2012-03-01", "2012-05-23", "2012-06-10", "2012-06-28"]
REPLAY_DAY = "2012-06-11T08:00"
REPLAY_SENSOR = "717608"
DIRECTIONS = ["缓解", "同档", "加重"]


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def load(path):
    with h5py.File(path) as f:
        group = f["df"]
        times = group["axis1"][:].astype("datetime64[ns]")
        speeds = group["block0_values"][:]
        ids = [x.decode() for x in group["block0_items"][:]]
    if speeds.shape != (len(times), len(ids)) or not np.all(np.diff(times) == np.timedelta64(5, "m")):
        raise ValueError("Expected a complete 5-minute timestamp grid in METR-LA.")
    if times[0] != np.datetime64(CUTS[0]) or times[-1] + np.timedelta64(5, "m") != np.datetime64(CUTS[-1]):
        raise ValueError("Source date coverage differs from this experiment.")
    return times.astype("datetime64[m]"), ids, speeds


def valid(values):
    return np.isfinite(values) & (values > 0)


def windows(series, start, stop):
    origins = np.arange(start + HISTORY - 1, stop - max(STEPS))
    x = series[origins[:, None] + np.arange(1 - HISTORY, 1)]
    y = series[origins[:, None] + STEPS]
    keep = valid(x).all(axis=1) & valid(y).all(axis=1)
    return origins[keep], x[keep], y[keep]


def ranks(speed, free, jam):
    index = np.clip(1 + 9 * (free - speed) / (free - jam), 1, 10)
    return np.searchsorted([bound for bound, _ in INDEX_BANDS], np.round(index, 3), side="right")


def metrics(part, sensor, model, origins, current, y, pred, free, jam):
    rows = []
    now = ranks(current[:, None], free, jam)
    actual_dir = np.sign(ranks(y, free, jam) - now)
    pred_dir = np.sign(ranks(pred, free, jam) - now)
    for j, step in enumerate(STEPS):
        truth, est = actual_dir[:, j], pred_dir[:, j]
        row = dict(split=part, sensor=sensor, model=model, minutes=int(step * 5), n=len(origins),
                   mae=float(np.abs(y[:, j] - pred[:, j]).mean()), trend_correct=int((est == truth).sum()))
        for code, name in [(-1, "easing"), (0, "same"), (1, "worsening")]:
            row[name + "_actual"] = int((truth == code).sum())
            row[name + "_correct"] = int(((truth == code) & (est == code)).sum())
        rows.append(row)
    return rows


def aggregate(rows):
    pooled = []
    for split, model, minute in sorted({(r["split"], r["model"], r["minutes"]) for r in rows}):
        part = [r for r in rows if (r["split"], r["model"], r["minutes"]) == (split, model, minute)]
        n = sum(r["n"] for r in part)
        row = dict(split=split, model=model, minutes=minute, n=n,
                   mae=sum(r["n"] * r["mae"] for r in part) / n)
        for key in ("trend_correct", "easing_actual", "easing_correct", "same_actual", "same_correct",
                    "worsening_actual", "worsening_correct"):
            row[key] = sum(r[key] for r in part)
        pooled.append(row)
    return pooled


def run(data, out):
    out.mkdir(exist_ok=True, parents=True)
    times, ids, speeds = load(data)
    boundaries = np.searchsorted(times, np.array(CUTS, dtype="datetime64[m]"))
    slices = list(zip(boundaries[:-1], boundaries[1:]))
    train_stop = boundaries[1]
    coverage = valid(speeds[:train_stop]).mean(axis=0)
    chosen = sorted(range(len(ids)), key=lambda i: (-coverage[i], ids[i]))[:4]
    calibration = speeds[:train_stop, chosen]
    jam, free = np.percentile(calibration[valid(calibration)], [5, 95])
    if not free > jam:
        raise ValueError("Training speeds do not support index calibration.")
    summary = dict(source_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
                   versions=dict(python=platform.python_version(), numpy=np.__version__, h5py=h5py.__version__,
                                 scikit_learn=sklearn.__version__, matplotlib=matplotlib.__version__),
                   dimensions=list(speeds.shape), invalid_cells=int((~valid(speeds)).sum()),
                   zeros=int((speeds == 0).sum()), nonfinite=int((~np.isfinite(speeds)).sum()),
                   split_boundaries=CUTS, sensors={}, v_free=float(free), v_jam=float(jam), seed=SEED)
    models, rows = {}, []
    for i in chosen:
        sid, v = ids[i], speeds[:, i]
        ot, xt, yt = windows(v, *slices[0])
        ov, xv, yv = windows(v, *slices[1])
        losses, candidates = {}, {}
        for leaf in LEAF_SIZES:
            rf = RandomForestRegressor(n_estimators=48, max_depth=12, min_samples_leaf=leaf,
                                       random_state=SEED, n_jobs=2)
            rf.fit(xt, yt)
            losses[leaf] = float(np.abs(rf.predict(xv) - yv).mean())
            candidates[leaf] = rf
        leaf = min(losses, key=losses.get)
        models[sid] = candidates[leaf]
        summary["sensors"][sid] = dict(train_coverage=float(coverage[i]), train_n=len(ot),
                                       val_n=len(ov), leaf=leaf, val_mae_all_horizons=losses)
        for name, prediction in [("persistence", np.repeat(xv[:, -1:], 3, axis=1)),
                                 ("forest", models[sid].predict(xv))]:
            rows.extend(metrics("validation", sid, name, ov, xv[:, -1], yv, prediction, free, jam))
    # At issue time only the observed prefix enters this operation. Save it before scoring the test period.
    t = int(np.searchsorted(times, np.datetime64(REPLAY_DAY)))
    assert times[t] == np.datetime64(REPLAY_DAY) and t - HISTORY + 1 >= boundaries[2]
    sensor = ids.index(REPLAY_SENSOR)
    history = speeds[t-HISTORY+1:t+1, sensor].copy()
    if not valid(history).all():
        raise ValueError("The predetermined replay lacks a complete observation history.")
    forecast = models[REPLAY_SENSOR].predict(history[None, :])[0]
    replay = dict(label="历史回放预测", origin=REPLAY_DAY, sensor=REPLAY_SENSOR,
                  history_times=times[t-HISTORY+1:t+1].astype(str).tolist(), history=history.tolist(),
                  target_times=times[t+STEPS].astype(str).tolist(), forest=forecast.tolist(),
                  persistence=[float(history[-1])] * 3)
    write_json(out / "issued_forecast.json", replay)
    truth = speeds[t+STEPS, sensor]
    comparison = []
    for j, step in enumerate(STEPS):
        row = dict(sensor=REPLAY_SENSOR, origin=REPLAY_DAY, target=replay["target_times"][j], minutes=int(step*5),
                   current=float(history[-1]), forest=float(forecast[j]), persistence=float(history[-1]),
                   observed=float(truth[j]) if valid(truth[j]) else None)
        for key in ("forest", "persistence", "observed"):
            if row[key] is not None:
                delta = np.sign(ranks(row[key], free, jam) - ranks(history[-1], free, jam))
                row[key+"_trend"] = DIRECTIONS[1 + int(delta)]
            else:
                row[key+"_trend"] = "缺测"
        comparison.append(row)
    write_rows(out / "replay.csv", comparison)
    for i in chosen:
        sid = ids[i]
        ot, xt, yt = windows(speeds[:, i], *slices[2])
        summary["sensors"][sid]["test_n"] = len(ot)
        prediction = models[sid].predict(xt)
        if sid == REPLAY_SENSOR and t in ot:
            np.testing.assert_allclose(prediction[ot == t][0], forecast, atol=1e-12, rtol=0)
        for name, pred in [("forest", prediction), ("persistence", np.repeat(xt[:, -1:], 3, axis=1))]:
            rows.extend(metrics("test", sid, name, ot, xt[:, -1], yt, pred, free, jam))
    write_rows(out / "by_sensor.csv", rows)
    pooled = aggregate(rows)
    write_rows(out / "metrics.csv", pooled)
    write_json(out / "run.json", summary)
    plot(replay, comparison, pooled, out / "replay.png")
    print(json.dumps({"sensors":summary["sensors"],"test":[r for r in pooled if r["split"]=="test"],
                      "replay":comparison}, ensure_ascii=False, indent=2))


def plot(replay, comparison, pooled, path):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import matplotlib.dates as mdates
    font = next((x.name for x in font_manager.fontManager.ttflist if "CJK" in x.name), None)
    if font:
        plt.rcParams["font.family"] = font
    zh = bool(font)
    fig, (ax, bx) = plt.subplots(2, figsize=(8.6, 7.3), constrained_layout=True, height_ratios=[1.3, 1])
    hist = np.array(replay["history_times"], dtype="datetime64[m]")
    target = np.array(replay["target_times"], dtype="datetime64[m]")
    ax.plot(hist, replay["history"], color="#233951", marker=".", label="历史实测" if zh else "Observed history")
    x = np.r_[hist[-1], target]
    for key, style, color, label in [("persistence","--s","#937038", "持续性基线" if zh else "Persistence"),
                                     ("forest","-o","#2667a1","随机森林" if zh else "Random forest"),
                                     ("observed",":D","#b63e46","事后实测" if zh else "Later observations")]:
        ax.plot(x, [replay["history"][-1]] + [r[key] for r in comparison], style, color=color, label=label)
    ax.axvline(hist[-1], color="#586979", ls=":", lw=1)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_title(("历史回放预测" if zh else "Historical replay forecast") +
                 " · " + replay["sensor"] + " · " + replay["origin"].replace("T"," "),loc="left")
    ax.set_ylabel("速度 (mph)" if zh else "Speed (mph)")
    ax.legend(ncol=2, loc="best", fontsize=9)
    for model, dx, color in [("persistence",-.17,"#937038"),("forest",.17,"#2667a1")]:
        vals = [r["mae"] for r in pooled if r["model"] == model and r["split"]=="test"]
        label = {"persistence":"持续性基线","forest":"随机森林"}[model] if zh else model
        bars = bx.bar(np.arange(3)+dx, vals, width=.32, color=color, label=label)
        bx.bar_label(bars, fmt="%.2f", padding=2)
    bx.set_xticks(np.arange(3), ["15 min","30 min","60 min"])
    bx.set_title("全部测试样本的速度误差" if zh else "Speed error across all test samples",loc="left")
    bx.set_ylabel("MAE (mph)")
    bx.set_ylim(0,bx.get_ylim()[1]*1.15)
    bx.legend()
    for a in (ax,bx):
        a.grid(axis="y",alpha=.2)
        a.spines[["top","right"]].set_visible(False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/METR-LA.h5")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    run(args.data, args.out)

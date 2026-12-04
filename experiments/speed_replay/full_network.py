"""All-sensor offline METR-LA evaluation, sharing the pilot's grid and scoring functions."""
import argparse
import hashlib
import json
import platform
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestRegressor

from run import (CUTS, HISTORY, LEAF_SIZES, ROOT, SEED, STEPS, aggregate, load, metrics,
                 ranks, valid, windows, write_json, write_rows)


def fit_sensor(sid, series, slices, free, jam, prediction_dir):
    ot, xt, yt = windows(series, *slices[0])
    ov, xv, yv = windows(series, *slices[1])
    losses = {}
    model = None
    best_loss = float("inf")
    for leaf in LEAF_SIZES:
        candidate = RandomForestRegressor(n_estimators=48, max_depth=12, min_samples_leaf=leaf,
                                          random_state=SEED, n_jobs=1)
        candidate.fit(xt, yt)
        loss = float(np.abs(candidate.predict(xv) - yv).mean())
        losses[leaf] = loss
        if loss < best_loss:
            model, best_loss = candidate, loss
    oe, xe, ye = windows(series, *slices[2])
    info = {"leaf": model.min_samples_leaf, "validation_losses": losses, "train_n": len(ot),
            "validation_n": len(ov), "test_n": len(oe)}
    rows = []
    for split, origins, x, y in [("validation", ov, xv, yv), ("test", oe, xe, ye)]:
        forest = model.predict(x)
        current = x[:, -1]
        if split == "test":
            np.savez_compressed(prediction_dir / f"{sid}.npz", origin=origins.astype("int32"),
                                current=current, truth=y, forest=forest)
        for name, pred in [("forest", forest), ("persistence", np.repeat(current[:, None], len(STEPS), axis=1))]:
            scored = metrics(split, sid, name, origins, current, y, pred, free, jam)
            predicted_worse = ranks(pred, free, jam) > ranks(current[:, None], free, jam)
            for row, n in zip(scored, predicted_worse.sum(axis=0)):
                row["worsening_predicted"] = int(n)
            rows.extend(scored)
    return sid, info, rows


def run(data, out, workers):
    out.mkdir(parents=True, exist_ok=True)
    prediction_dir = out / "predictions"
    prediction_dir.mkdir(exist_ok=True)
    times, ids, speeds = load(data)
    cuts = np.searchsorted(times, np.array(CUTS, dtype=times.dtype))
    slices = list(zip(cuts[:-1], cuts[1:]))
    train = speeds[:cuts[1]]
    jam, free = np.percentile(train[valid(train)], [5, 95])
    print(f"Training on {len(ids)} sensors with {workers} workers", flush=True)
    by_id = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(fit_sensor, sid, speeds[:, i], slices, free, jam, prediction_dir)
                for i, sid in enumerate(ids)]
        for done, job in enumerate(as_completed(jobs), 1):
            sid, info, rows = job.result()
            by_id[sid] = info, rows
            if done % 10 == 0 or done == len(ids):
                print(f"Completed {done}/{len(ids)}", flush=True)
    rows = [row for sid in ids for row in by_id[sid][1]]
    pooled = aggregate(rows)
    for row in pooled:
        matching = [r for r in rows if (r["split"], r["model"], r["minutes"]) ==
                    (row["split"], row["model"], row["minutes"])]
        row["worsening_predicted"] = sum(r["worsening_predicted"] for r in matching)
        row["sensor_mean_mae"] = np.mean([r["mae"] for r in matching])
    write_rows(out / "by_sensor.csv", rows)
    write_rows(out / "metrics.csv", pooled)
    write_json(out / "run.json", dict(
        source_sha256=hashlib.sha256(data.read_bytes()).hexdigest(), shape=list(speeds.shape),
        valid_cells=int(valid(speeds).sum()), origin_zero=str(times[0]), origin_step_minutes=5,
        cuts=CUTS, seed=SEED, lag_count=HISTORY, horizon_minutes=(5*STEPS).tolist(),
        v_free=float(free), v_jam=float(jam),
        possible_origins={name: int((b-a-HISTORY-max(STEPS)+1)*len(ids))
                          for name,(a,b) in zip(("train","validation","test"),slices)},
        versions=dict(python=platform.python_version(),numpy=np.__version__,
                      sklearn=sklearn.__version__,h5py=h5py.__version__),
        sensors={sid:by_id[sid][0] for sid in ids}))
    return pooled


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/METR-LA.h5")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent/"full_results")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for metric in run(args.data,args.out,args.workers):
        if metric["split"]=="test":
            print(json.dumps(metric))

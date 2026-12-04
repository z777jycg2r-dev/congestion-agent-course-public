"""Verify all archived test forecasts against the original file and summarize the network evaluation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from run import (DIRECTIONS, INDEX_BANDS, REPLAY_DAY, REPLAY_SENSOR, ROOT, STEPS, load, plot,
                 write_rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def grade(values, free, jam):
    clipped = np.round(np.clip(1 + 9 * (free - values) / (free - jam), 1, 10), 3)
    return np.digitize(clipped, [val for val, _ in INDEX_BANDS[:-1]])


def verify(data, out):
    meta = json.loads((out / "run.json").read_text())
    times, ids, values = load(data)
    assert len(ids) == len(set(ids)) == len(meta["sensors"]) and set(ids) == set(meta["sensors"])
    first = int(np.searchsorted(times, np.datetime64(meta["cuts"][2])))
    train = values[times < np.datetime64(meta["cuts"][1])]
    limits = np.percentile(train[np.isfinite(train) & (train > 0)], [5,95])
    np.testing.assert_allclose(limits,[meta["v_jam"],meta["v_free"]],rtol=0,atol=1e-12)

    def grades(v):
        return grade(v, meta["v_free"], meta["v_jam"])

    info = { (r["sensor"],r["model"],int(r["minutes"])):r for r in read_csv(out/"by_sensor.csv")
             if r["split"] == "test" }
    pooled = read_csv(out/"metrics.csv")
    daily = {}
    expected = np.zeros((2,3))
    n_all = 0
    replay = None
    for idx, sid in enumerate(ids):
        with np.load(out/"predictions"/f"{sid}.npz",allow_pickle=False) as z:
            origin, current, truth, pred = (z[k] for k in ("origin","current","truth","forest"))
        window = np.lib.stride_tricks.sliding_window_view(values[first:,idx],24)
        need = window[:, [*range(12),14,17,23]]
        complete = np.isfinite(need).all(axis=1) & (need>0).all(axis=1)
        np.testing.assert_array_equal(origin, np.flatnonzero(complete)+first+11)
        np.testing.assert_array_equal(current, values[origin,idx])
        np.testing.assert_array_equal(truth, values[origin[:,None]+STEPS,idx])
        assert np.isfinite(pred).all() and len(origin)==meta["sensors"][sid]["test_n"]
        n_all += len(origin)
        errors = [abs(current[:,None]-truth), abs(pred-truth)]
        expected += [err.sum(axis=0) for err in errors]
        days = times[origin].astype("datetime64[D]")
        for day in np.unique(days):
            date = str(day)
            if date not in daily:
                daily[date] = [np.zeros(3),np.zeros(3),0]
            mask = days==day
            daily[date][0] += errors[0][mask].sum(axis=0)
            daily[date][1] += errors[1][mask].sum(axis=0)
            daily[date][2] += int(mask.sum())
        current_band = grades(current[:,None])
        actual_change = np.sign(grades(truth)-current_band)
        for k,(model,forecast) in enumerate((("persistence",current[:,None]),("forest",pred))):
            change = np.broadcast_to(np.sign(grades(forecast)-current_band),truth.shape)
            for col,step in enumerate(STEPS):
                r=info[sid,model,int(step*5)]
                np.testing.assert_allclose(float(r["mae"]), errors[k][:,col].mean(), atol=1e-10,rtol=0)
                assert int(r["n"]) == len(origin)
                actual, issued = actual_change[:,col], change[:,col]
                assert int(r["trend_correct"])==int((actual==issued).sum())
                assert int(r["worsening_predicted"])==int((issued==1).sum())
                for sign,name in [(-1,"easing"),(0,"same"),(1,"worsening")]:
                    assert int(r[name+"_correct"])==int(((issued==sign)&(actual==sign)).sum())
                    assert int(r[name+"_actual"])==int((actual==sign).sum())
        if sid == REPLAY_SENSOR:
            t = int(np.searchsorted(times,np.datetime64(REPLAY_DAY)))
            j, = np.flatnonzero(origin==t)
            history = values[t-11:t+1,idx]
            replay = {"sensor":sid,"origin":REPLAY_DAY,"history":history.tolist(),
                      "history_times":times[t-11:t+1].astype(str).tolist(),
                      "target_times":times[t+STEPS].astype(str).tolist()}
            comparison = []
            for col,step in enumerate(STEPS):
                change = int(np.sign(grades(pred[j,col])-current_band[j,0]))
                comparison.append(dict(sensor=sid,origin=REPLAY_DAY,target=str(times[t+step]),
                                       minutes=int(step*5),current=float(current[j]),
                                       forest=float(pred[j,col]),persistence=float(current[j]),
                                       observed=float(truth[j,col]),forest_trend=DIRECTIONS[1+change],
                                       observed_trend=DIRECTIONS[1+int(actual_change[j,col])]))
    rows = []
    for col, step in enumerate(STEPS):
        minutes = int(step*5)
        def get(model):
            return next(r for r in pooled if r["split"]=="test" and r["model"]==model and int(r["minutes"])==minutes)
        base, forest = get("persistence"),get("forest")
        b, f = float(base["mae"]),float(forest["mae"])
        np.testing.assert_allclose([b,f],expected[:,col]/n_all,atol=1e-10,rtol=0)
        assert n_all == int(base["n"]) == int(forest["n"])
        diffs = np.array([float(info[s,"persistence",minutes]["mae"])-float(info[s,"forest",minutes]["mae"]) for s in ids])
        worst = int(diffs.argmin())
        counts = {k:sum(int(info[s,"forest",minutes][k]) for s in ids) for k in
                  ("trend_correct","worsening_correct","worsening_actual","worsening_predicted","easing_correct","easing_actual")}
        assert all(v==int(forest[k]) for k,v in counts.items())
        rows.append(dict(minutes=minutes,n=n_all,mae_baseline=b,mae_forest=f,gain_pct=100*(1-f/b),
                         sensors_improved=int((diffs>0).sum()),sensors_tied=int((diffs==0).sum()),
                         sensors_worse=int((diffs<0).sum()),min_gain_sensor=ids[worst],min_gain_mph=float(diffs[worst]),
                         days_improved=sum(bool(a[col]>e[col]) for a,e,_ in daily.values()),days_scored=len(daily),
                         accuracy=counts["trend_correct"]/n_all,baseline_accuracy=int(base["trend_correct"])/n_all,
                         worsening_recall=counts["worsening_correct"]/counts["worsening_actual"],
                         worsening_precision=counts["worsening_correct"]/counts["worsening_predicted"],
                         easing_recall=counts["easing_correct"]/counts["easing_actual"]))
    write_rows(out/"test_summary.csv",rows)
    write_rows(out/"daily.csv",[dict(date=d,minutes=int(step*5),n=n,baseline=a[j]/n,forest=e[j]/n)
               for d,(a,e,n) in sorted(daily.items()) for j,step in enumerate(STEPS)])
    write_rows(out/"replay.csv",comparison)
    plot(replay,comparison,[dict(split=r["split"],model=r["model"],minutes=int(r["minutes"]),mae=float(r["mae"])) for r in pooled],out/"replay.png")
    print(f"Verified source times, current speeds, target speeds, MAEs and trend counts for {len(ids)} sensors, {n_all} test origins.")
    for row in rows:print(json.dumps(row))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"data/METR-LA.h5")
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"full_results")
    args=parser.parse_args()
    verify(args.data,args.out)

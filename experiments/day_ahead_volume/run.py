"""Day-ahead hourly vehicle counts at a single Los Angeles detector."""
from pathlib import Path
import hashlib
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor

HERE = Path(__file__).resolve().parent
RAW = HERE / "data/Dodgers.data"
OUT = HERE / "results"
ID = "UCI-Dodgers"  # Dataset-local label; source file does not include a PeMS station ID.
SHA256 = "62c3853294fd97d229a92bb321b2cc91b4141c8956d6e77ce88ce8eed9e8d46d"
FEATURES = ["weekly_mean", "week_1", "week_2", "week_3", "week_4",
            "recent_hour_mean", "hour", "weekday", "is_weekend"]


def read_hourly():
    if hashlib.sha256(RAW.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Raw file differs from the verified source.")
    raw = pd.read_csv(RAW, names=["time", "vehicles"])
    ts = pd.to_datetime(raw.time, format="%m/%d/%Y %H:%M")
    expected = pd.date_range(ts.iloc[0], ts.iloc[-1], freq="5min")
    assert pd.DatetimeIndex(ts).equals(expected) and set(raw.vehicles[raw.vehicles<0])=={-1}
    counts = pd.Series(raw.vehicles.to_numpy(), index=pd.DatetimeIndex(ts)).where(lambda s:s>=0)
    buckets = counts.resample("h")
    h = pd.DataFrame({"station":ID, "valid_5min":buckets.count(), "vehicles":buckets.sum(min_count=12).astype("Int64")})
    h.index.name = "hour_start_local"
    h.to_csv(OUT/"hourly_counts.csv")
    return h.vehicles.astype(float), {"rows":len(raw),"missing_5min":int(counts.isna().sum()),
                                       "zero_5min":int((counts==0).sum()),"hours":len(h),
                                       "complete_hours":int(h.vehicles.count())}


def features_for_day(prefix, day):
    # 20:00 the evening before: 19:00-19:59 is the latest completed count bucket.
    issue = day - pd.Timedelta(hours=4)
    assert prefix.index.max() <= issue-pd.Timedelta(hours=1)
    rows = []
    for h in range(24):
        target = day+pd.Timedelta(hours=h)
        week_times = [target-pd.Timedelta(days=7*j) for j in range(1,5)]
        week_values = prefix.reindex(week_times).dropna()
        previous = prefix[prefix.index.hour==h].dropna()
        if week_values.empty:
            # Sparse-data fallback, still strictly historical and same day of week/hour when available.
            older = previous[previous.index.weekday==target.weekday()]
            fallback = older.mean() if len(older) else previous.mean()
            if not np.isfinite(fallback):
                raise ValueError("Insufficient historical counts.")
            base = float(fallback)
        else:
            base = float(week_values.mean())
        recent = previous.tail(7).mean()
        vals = prefix.reindex(week_times).fillna(base).to_numpy()
        rows.append([issue,target,len(week_values),base,*vals,float(recent) if np.isfinite(recent) else base,
                     h,target.weekday(),int(target.weekday()>=5)])
    return pd.DataFrame(rows,columns=["issue_local","target_hour_local","n_weekly_refs",*FEATURES])


def peak_scores(frame, model):
    rows=[]
    for day,g in frame.groupby(frame.target_hour_local.dt.date):
        if len(g)!=24 or g.observed.isna().any():
            continue
        peak_true=int(g.loc[g.observed.idxmax(),"hour"])
        peak_pred=int(g.loc[g[model].idxmax(),"hour"])
        rows.append({"date":str(day),"model":model,"actual_peak_hour":peak_true,
                     "predicted_peak_hour":peak_pred,"peak_hour_abs_error":abs(peak_pred-peak_true),
                     "actual_peak_count":int(g.observed.max()),"predicted_peak_count":float(g[model].max()),
                     "daily_total_abs_error":abs(float(g[model].sum()-g.observed.sum()))})
    return rows


def plot_day(frame):
    g=frame[frame.target_hour_local.dt.date==pd.Timestamp("2005-09-01").date()]
    assert len(g)==24 and g.observed.notna().all()
    font=next((f.name for f in font_manager.fontManager.ttflist if "CJK" in f.name),None)
    if font:plt.rcParams["font.family"]=font
    fig,ax=plt.subplots(figsize=(9,4.3),layout="constrained")
    labels=["事后实测","过去四周同星期均值","随机森林"] if font else ["Observed","Same hour in past four weeks","Random forest"]
    for k,label,color,style in zip(["observed","weekly_mean","forest"],labels,["#192f45","#94652c","#287f72"],["-o","--","-."]):
        ax.plot(g.hour,g[k],style,label=label,color=color,markersize=4)
    ax.set(title="洛杉矶 · 次日逐小时车流量回放 · 2005-09-01" if font else "Los Angeles day-ahead traffic volume · 2005-09-01",
           xlabel="目标小时（观测点钟面时间）" if font else "Target hour (source clock)",
           ylabel="车辆数（辆/小时）" if font else "Vehicles per hour",xticks=range(0,24,2),ylim=(0,None))
    ax.grid(axis="y",alpha=.2)
    ax.spines[["right","top"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(OUT/"replay.png",dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    h,quality=read_hourly()
    dates=pd.date_range("2005-05-08","2005-09-30")
    frames=[]
    for day in dates:
        issue=day-pd.Timedelta(hours=4)
        frames.append(features_for_day(h.loc[:issue-pd.Timedelta(hours=1)],day))
    f=pd.concat(frames,ignore_index=True)
    f["observed"]=h.reindex(f.target_hour_local).to_numpy()
    f["split"]=np.select([f.target_hour_local<"2005-08-01",f.target_hour_local<"2005-09-01"],["train","validation"],default="test")
    train=f[(f.split=="train")&f.observed.notna()]
    val=f[(f.split=="validation")&f.observed.notna()]
    scores={};models={}
    # The August evaluation and September test are run with frozen parameters.
    # Last training label must be known at the first validation forecast.
    train=train[train.target_hour_local+pd.Timedelta(hours=1)<=val.issue_local.min()]
    # No August target later than the Sept 1 issue can influence model selection.
    vselect=val[val.target_hour_local+pd.Timedelta(hours=1)<=f.loc[f.split=="test","issue_local"].min()]
    for leaf in [5,20]:
        rf=RandomForestRegressor(n_estimators=120,min_samples_leaf=leaf,max_depth=10,random_state=42,n_jobs=2)
        rf.fit(train[FEATURES],train.observed)
        scores[leaf]=float(np.abs(rf.predict(vselect[FEATURES])-vselect.observed).mean())
        models[leaf]=rf
    leaf=min(scores,key=scores.get)
    baseline_val=float(abs(vselect.weekly_mean-vselect.observed).mean())
    choice="forest" if scores[leaf]<baseline_val else "weekly_mean"
    scored=f[f.split!="train"].copy()
    scored["forest"]=models[leaf].predict(scored[FEATURES])
    scored["issued_forecast"]=scored[choice]
    scored[["split","issue_local","target_hour_local","n_weekly_refs","weekly_mean","forest","issued_forecast","observed"]].to_csv(OUT/"forecasts.csv",index=False)
    metrics=[];peaks=[]
    for split,g in scored.groupby("split"):
        good=g.dropna(subset=["observed"])
        for model in ["weekly_mean","forest"]:
            errors=good[model]-good.observed
            p=peak_scores(g,model)
            peaks.extend(p)
            metrics.append(dict(split=split,model=model,forecast_hours=len(g),scored_hours=len(good),
                                mae=float(errors.abs().mean()),rmse=float(np.sqrt((errors**2).mean())),
                                wape=float(errors.abs().sum()/good.observed.sum()),complete_days=len(p),
                                mean_peak_time_abs_error_hours=float(np.mean([r["peak_hour_abs_error"] for r in p])),
                                mean_daily_total_abs_error=float(np.mean([r["daily_total_abs_error"] for r in p]))))
    pd.DataFrame(metrics).to_csv(OUT/"metrics.csv",index=False)
    pd.DataFrame(peaks).to_csv(OUT/"peaks.csv",index=False)
    plot_day(scored)
    facts=dict(data_sha256=SHA256,station=ID,quality=quality,training_hours=len(train),selection_hours=len(vselect),
               validation_mae_by_leaf=scores,baseline_selection_mae=baseline_val,forest_leaf=leaf,selected_method=choice,
               columns=FEATURES, versions=dict(python=sys.version.split()[0],sklearn=sklearn.__version__,
               pandas=pd.__version__, numpy=np.__version__, matplotlib=matplotlib.__version__))
    (OUT/"run.json").write_text(json.dumps(facts,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(facts);print(pd.DataFrame(metrics).to_string(index=False))


if __name__=="__main__":main()

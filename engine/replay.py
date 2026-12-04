"""Read the two evaluated historical forecasts without fitting models on web requests."""
import csv
import json
import re
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path

from engine.schema import INDEX_BANDS

ROOT = Path(__file__).resolve().parents[1] / "experiments"
SPEED = ROOT / "speed_replay/full_results"
VOLUME = ROOT / "day_ahead_volume/results"
TOOL = "forecast_replay"
STEPS = (15, 30, 60)
EPOCH = datetime(2012, 3, 1)
REFERENCE = datetime(2012, 6, 11, 8)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=1)
def speed_scores():
    scores = {}
    for r in rows(SPEED / "by_sensor.csv"):
        if r["split"] == "test":
            score = scores.setdefault(r["sensor"], {}).setdefault(int(r["minutes"]), {})
            score[r["model"]] = round(float(r["mae"]), 2)
            if r["model"] == "forest":
                score.update(n=int(r["n"]), trend_accuracy=round(int(r["trend_correct"])/int(r["n"])*100, 1))
    return scores


@lru_cache(maxsize=1)
def volume_results():
    scores = {r["model"]: r for r in rows(VOLUME / "metrics.csv") if r["split"] == "test"}
    days = {}
    for r in rows(VOLUME / "forecasts.csv"):
        if r["split"] == "test":
            days.setdefault(r["target_hour_local"][:10], []).append(r)
    return scores, days


@lru_cache(maxsize=16)
def archive(sensor):
    import numpy as np
    with np.load(SPEED / "predictions" / (sensor + ".npz"), allow_pickle=False) as z:
        return {k: z[k] for k in ("origin","forest","truth","current")}


@lru_cache(maxsize=1)
def network_metrics():
    return rows(SPEED / "test_summary.csv")


@lru_cache(maxsize=1)
def calibration():
    with (SPEED / "run.json").open(encoding="utf-8") as f:
        run = json.load(f)
    return run["v_free"], run["v_jam"]


def band(speed):
    free,jam = calibration()
    score = round(min(10, max(1, 1 + 9*(free-speed)/(free-jam))),3)
    return next(i for i,(threshold,_) in enumerate(INDEX_BANDS) if score < threshold)


def matches(q):
    if re.search(r"恶化最重|为什么.*[说叫].*预测|模型原理|原理是什么|事故原因|天气原因", q):
        return False
    return bool(re.search(r"预测|预报|预估|forecast|predict|dự báo|dự đoán", q, re.I) or
                re.search(r"(?:传感器|检测器|\d{6}).*(?:精度|准不准|预测误差)",q) or
                re.search(r"(?:未来|接下来|明天|次日).*(?:速度|堵|车流|交通量|几辆|多少辆)", q))


def parameters(q, previous=None):
    prior = dict(previous or {})
    volume = re.search(r"流量|车流|交通流|几辆|多少辆|dodgers|volume|vehicle count|lưu lượng", q, re.I)
    speed = re.search(r"车速|速度|拥堵|speed|tốc độ|\d{6}", q, re.I)
    kind = "volume" if volume else "speed" if speed else prior.get("forecast","speed")
    p = prior if prior.get("forecast")==kind else {}
    p["forecast"] = kind
    ids = re.findall(r"(?<!\d)\d{6}(?!\d)",q)
    if ids:
        p["sensor"] = ids[0] if len(set(ids))==1 else "multiple"
    dates = re.findall(r"(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})", q)
    if dates:
        p["date"] = "%04d-%02d-%02d" % tuple(map(int,dates[0])) if len(dates)==1 else "multiple"
        p.pop("time",None)
    elif re.search(r"(?<!\d)(?:19|20)\d{2}(?!\d)年?|\d{1,2}月\d{1,2}[日号]",q):
        p["date"] = "incomplete"
    clock = re.search(r"(?<!\d)(\d{1,2})[:：](\d\d)(?!\d)|(?<!\d)(\d{1,2})\s*[点點](?:(半)|(\d{1,2})分)?",q)
    if clock:
        hour = int(clock[1] or clock[3])
        if ("下午" in q or "晚上" in q) and hour<12:
            hour += 12
        minute = int(clock[2] or clock[5] or (30 if clock[4] else 0))
        p["time"] = f"{hour:02}:{minute:02}"
    lead = re.search(r"(\d+)\s*(?:分钟|min(?:utes?)?\b|phút)", q,re.I)
    if lead:
        p["minutes"] = lead[1]
    elif "半小时" in q:
        p["minutes"] = "30"
    elif re.search(r"(?:[一1]个?小时|one hour)", q,re.I):
        p["minutes"] = "60"
    if kind=="speed" and re.search(r"未来.{0,4}(?:周|天|星期)|下周",q):
        p["minutes"]="unsupported"
    if kind=="speed" and re.search(r"(?:\d+|[两二三四五六七八九十]+)个?小时",q) and not re.search(r"(?<!\d)1个?小时",q):
        p["minutes"]="unsupported"
    return p


def query(params):
    p = {k:str(v) for k,v in params.items() if k in ("forecast","sensor","date","time","minutes") and v}
    result = {"available":False,"params":p}
    try:
        if p.get("date"):
            p["date"] = date.fromisoformat(p["date"]).isoformat()
        if p.get("time"):
            p["time"]=datetime.strptime(p["time"],"%H:%M").strftime("%H:%M")
        if p.get("forecast") == "volume":
            if p.get("sensor") not in (None,"UCI-Dodgers") or "minutes" in p:
                return dict(result, reason="volume_scope")
            scores, days = volume_results()
            day = p.get("date","2005-09-01")
            if day not in days:
                return dict(result,reason="volume_dates")
            p.update(date=day,sensor="UCI-Dodgers")
            rr=days[day]
            series=[{"time":r["target_hour_local"][11:16], "forecast":round(float(r["issued_forecast"]),2),
                     "actual":round(float(r["observed"]),2) if r["observed"] else None,
                     "baseline":round(float(r["weekly_mean"]),2)} for r in rr]
            if "time" in p and p["time"] not in [r["time"] for r in series]:
                return dict(result,reason="hour")
            s = scores["forest"]
            return dict(result,available=True,series=series,issued=rr[0]["issue_local"][:16],unit="veh/h",
                        accuracy=[dict(forest=round(float(s["mae"]),2),persistence=round(float(scores["weekly_mean"]["mae"]),2),n=int(s["scored_hours"]))])
        if p.get("forecast")!="speed":
            return dict(result,reason="kind")
        scores=speed_scores()
        sid=p.get("sensor","717608")
        if sid not in scores:
            return dict(result,reason="sensor")
        if p.get("minutes") and p["minutes"] not in ("15","30","60"):
            return dict(result,reason="horizon")
        accuracy = [dict(minutes=m,**scores[sid][m]) for m in STEPS]
        p["sensor"]=sid
        z=archive(sid)
        origins=z["origin"]
        day=p.get("date",REFERENCE.date().isoformat())
        if not "2012-06-10" <= day <= "2012-06-27":
            return dict(result,reason="speed_dates")
        start=datetime.fromisoformat(day)
        slot=int((start-EPOCH).total_seconds()//300)
        if "time" in p:
            stamp=datetime.fromisoformat(day+"T"+p["time"])
            if stamp.minute % 5:
                return dict(result,reason="sample",unit="mph",accuracy=accuracy)
            wanted=int((stamp-EPOCH).total_seconds()//300)
            i=int(origins.searchsorted(wanted))
            if i==len(origins) or origins[i]!=wanted:
                return dict(result,reason="sample",unit="mph",accuracy=accuracy)
        elif "date" in p:
            i=int(origins.searchsorted(slot))
            if i==len(origins) or origins[i]>=slot+288:
                return dict(result,reason="sample",unit="mph",accuracy=accuracy)
        else:
            i=min(int(origins.searchsorted(int((REFERENCE-EPOCH).total_seconds()//300))),len(origins)-1)
        issue=EPOCH+timedelta(minutes=int(origins[i])*5)
        p.update(sensor=sid,date=issue.date().isoformat(),time=issue.strftime("%H:%M"))
        now_band=band(float(z["current"][i]))
        series=[dict(minutes=m,direction=(band(float(z["forest"][i,j]))-now_band),
                     time=(issue+timedelta(minutes=m)).strftime("%H:%M"),
                     forecast=round(float(z["forest"][i,j]),2),actual=round(float(z["truth"][i,j]),2),
                     baseline=round(float(z["current"][i]),2)) for j,m in enumerate(STEPS)]
        return dict(result,available=True,issued=issue.isoformat(" ",timespec="minutes"),unit="mph",series=series,
                    accuracy=accuracy)
    except (ValueError,OverflowError):
        return dict(result,reason="date")
    except (FileNotFoundError,OSError,ImportError):
        return dict(result,reason="files")


ERRORS={
    "date":"请指定一个有效日期和时间。", "kind":"请选择车速或车流量预测。",
    "sensor":"请选择已接入的一个 METR-LA 六位传感器编号。",
    "horizon":"车速回放支持未来 15、30、60 分钟。",
    "volume_scope":"逐小时车流量预测仅覆盖 UCI-Dodgers 匝道。METR-LA 点位提供车速预测。",
    "volume_dates":"车流量预测可查的目标日期为 2005-09-01 至 2005-09-30。",
    "speed_dates":"车速预测可查的起报日期为 2012-06-10 至 2012-06-27。",
    "sample":"该点在指定时刻缺少完整的回放样本。可另选一个五分钟整点。",
    "hour":"车流量按整小时提供，可查 00:00 至 23:00。",
    "files":"本次部署缺少预测实验文件，暂时无法读取。"}
def describe(r,lang="zh"):
    if not r["available"]:
        en = {"sensor":"Select one six-digit METR-LA sensor ID.", "horizon":"Available speed horizons: 15, 30 and 60 minutes.",
              "volume_scope":"Hourly volume is available only for UCI-Dodgers.", "volume_dates":"Volume target dates: 2005-09-01 to 2005-09-30.",
              "speed_dates":"Speed issue dates: 2012-06-10 to 2012-06-27.", "sample":"No complete sample at this issue time.",
              "date":"Specify one valid full date and time.", "hour":"Volume targets use whole hours."}
        vi = {"sensor":"Hãy chọn một mã METR-LA gồm sáu chữ số.", "horizon":"Các kỳ dự báo: 15, 30 và 60 phút.",
              "volume_scope":"Chỉ có lưu lượng theo giờ tại UCI-Dodgers.", "volume_dates":"Ngày đích: 2005-09-01 đến 2005-09-30.",
              "speed_dates":"Ngày lập dự báo: 2012-06-10 đến 2012-06-27.", "sample":"Thiếu mẫu tại thời điểm này.",
              "date":"Hãy nhập một ngày giờ hợp lệ.", "hour":"Lưu lượng được dự báo theo giờ tròn."}
        return (en.get(r["reason"],"Forecast unavailable.") if lang=="en" else
                vi.get(r["reason"],"Dự báo không khả dụng.") if lang=="vi" else ERRORS[r["reason"]])
    p=r["params"]
    volume=p["forecast"]=="volume"
    if volume:
        peak=max(r["series"], key=lambda v:v["forecast"])
        point=next((x for x in r["series"] if x["time"]==p.get("time")),peak)
        a=r["accuracy"][0]
        prefix={"en":"Historical replay · predicted hourly volume","vi":"Phát lại lịch sử · lưu lượng dự báo"}.get(lang,"历史回放 · 次日逐小时车流量")
        label={"en":"peak","vi":"cao điểm"}.get(lang,"预测高峰") if not p.get("time") else ""
        return (f"{prefix} · UCI-Dodgers · {r['issued']} → {p['date']}\n"
                f"{label} {point['time']} · {point['forecast']:.0f} veh/h\n"
                f"{'测试期平均绝对误差' if lang not in ('en','vi') else 'Test MAE'} {a['forest']:.2f} veh/h · n={a['n']}")
    selected=[(pt,a) for pt,a in zip(r["series"],r["accuracy"]) if not p.get("minutes") or str(pt["minutes"])==p["minutes"]]
    heading={"en":"Historical speed forecast","vi":"Phát lại dự báo tốc độ"}.get(lang,"历史车速预测回放")
    directions = {"en":("easing","same band","worsening"), "vi":("giảm","cùng mức","tăng")}.get(lang,("缓解","同档","加重"))
    return f"{heading} · {p['sensor']} · {r['issued']}\n"+"\n".join(
        f"+{pt['minutes']} min · {pt['forecast']:.2f} mph · {directions[(pt['direction']>0)-(pt['direction']<0)+1]}（{'该点测试平均误差' if lang not in ('en','vi') else 'test MAE'} {a['forest']:.2f} mph）" for pt,a in selected)

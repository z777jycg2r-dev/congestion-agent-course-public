"""Run offline from the application directory. Publish only a complete database."""
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import h5py
import numpy as np
from engine import evidence, knowledge, measures, hourly_speed
from engine.adapters import from_metr_la

synonyms = {
    "M01":"早高峰 晚高峰 反复拥堵 天天堵 排队 信号配时 rush hour recurring congestion giờ cao điểm",
    "M02":"改道 分流 绕开 替代路线 detour diversion alternate route đường vòng",
    "M03":"车祸 撞车 追尾 交通事故 清障 crash accident incident tai nạn",
    "M04":"修路 道路施工 占道 封道 养护 roadwork construction lane closure thi công",
    "M05":"下雨 暴雨 大雾 雨雪 能见度 weather rain fog storm mưa sương mù",
}


def build(db):
    source = Path("data/METR-LA.h5")
    stats = json.loads(Path("data/dashboard_stats.json").read_text(encoding="utf8"))
    if hashlib.md5(source.read_bytes()).hexdigest() != stats["source_md5"]:
        raise ValueError("METR-LA source mismatch")
    db.executescript("""
        CREATE VIRTUAL TABLE docs USING fts5(category UNINDEXED,key UNINDEXED,keywords,body,tokenize='unicode61 remove_diacritics 2');
        CREATE TABLE speeds(day TEXT,sensor TEXT,hour INTEGER,total REAL,n INTEGER,
                     PRIMARY KEY(day,sensor,hour)) WITHOUT ROWID;
        CREATE TABLE provenance(source_md5 TEXT);
    """)
    db.execute("INSERT INTO provenance VALUES (?)", (stats["source_md5"],))
    def index(category, key, keywords, body):
        db.execute("INSERT INTO docs VALUES (?,?,?,?)",
                   (category,key," ".join(evidence.terms(keywords))," ".join(evidence.terms(body))))
    for key, note in knowledge.NOTES.items():
        index("note",key,note["terms"]," ".join(" ".join(v) for v in note["i18n"].values()))
    for m in measures.MEASURES:
        index("measure",m["id"],m["problem_type"]+" "+synonyms[m["id"]],m["suggestion"])
    meta = from_metr_la(str(source)).meta
    with h5py.File(source) as f:
        group = f[meta["h5_group"]]
        clock = group[hourly_speed._resolve_time_axis(meta, group)][:].astype("datetime64["+meta["time_unit"]+"]")
        labels = group["block0_items"][:]
        ids = [s.decode() if isinstance(s,bytes) else str(s) for s in labels]
        days = clock.astype("datetime64[D]")
        if len(set(ids)) != 207 or len(np.unique(days)) != 119:
            raise ValueError("unexpected dataset")
        for day in np.unique(days):
            lo,hi = np.searchsorted(days,[day,day+np.timedelta64(1,"D")])
            expected = day + np.arange(288)*np.timedelta64(5,"m")
            if not np.array_equal(clock[lo:hi],expected):
                raise ValueError(str(day))
            values = group["block0_values"][lo:hi].reshape(24,12,len(ids))
            valid = np.isfinite(values) & (values>0)
            sums = np.where(valid,values,0).sum(axis=1,dtype=np.float64)
            counts = valid.sum(axis=1)
            db.executemany("INSERT INTO speeds VALUES(?,?,?,?,?)",
                           ((str(day),sid,h,float(sums[h,i]),int(counts[h,i]))
                            for i,sid in enumerate(ids) for h in range(24)))
    print(db.execute("SELECT count(*),sum(n) FROM speeds").fetchone())
    print(db.execute("SELECT category,count(*) FROM docs GROUP BY category").fetchall())


if __name__ == "__main__":
    tmp = evidence.DATABASE.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    with closing(sqlite3.connect(tmp)) as db, db:
        build(db)
    tmp.replace(evidence.DATABASE)

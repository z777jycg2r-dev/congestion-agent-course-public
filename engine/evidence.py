"""Read-only search and observed-speed facts shared by the tools and map."""
import re
import sqlite3
import unicodedata
from contextlib import closing
from pathlib import Path

DATABASE = Path(__file__).resolve().parents[1] / "data/evidence.sqlite"


def connection():
    return sqlite3.connect(DATABASE.as_uri() + "?mode=ro&immutable=1", uri=True)


def terms(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    for word in re.findall(r"[\u3400-\u9fff]+|[^\W_\u3400-\u9fff]+", text):
        if "\u3400" <= word[0] <= "\u9fff":
            yield from (word[i:i+2] for i in range(len(word)-1))
        elif len(word) > 1 and word not in {"the","is","of","to","in","and","how","can","what","do","for","on","la","là","của"}:
            yield word


def search(category, query):
    words = sorted(set(terms(query or "")))[:64]
    if not words:
        return []
    expression = " OR ".join('"' + word + '"' for word in words)
    with closing(connection()) as db:
        rows = db.execute("""SELECT key FROM docs WHERE docs MATCH ? AND category=?
                             ORDER BY bm25(docs,0,0,4,1), key""", (expression, category))
        return [key for key, in rows]


def profile(start, end, sensor=None):
    sql = """SELECT hour, SUM(total)/SUM(n), SUM(n) FROM speeds
             WHERE day BETWEEN ? AND ?"""
    args = [start, end]
    if sensor is not None:
        sql += " AND sensor=?"
        args.append(str(sensor))
    with closing(connection()) as db:
        return [dict(hour=h, mean=avg, n_valid=n)
                for h,avg,n in db.execute(sql + " GROUP BY hour ORDER BY hour", args)]


def day_layer(day):
    layer = {}
    with closing(connection()) as db:
        for sid, hour, avg, n in db.execute(
                "SELECT sensor,hour,total/n,n FROM speeds WHERE day=?", (day,)):
            layer.setdefault(sid, [None]*24)[hour] = [avg if n else None, n]
    return layer


def hourly_summary(day, members=None, sensor=None):
    """Pool valid samples, including zero-count rows to preserve gaps."""
    sql = """SELECT hour, SUM(total), SUM(n), COUNT(*), COUNT(NULLIF(n,0)) FROM speeds WHERE day=?"""
    args = [day]
    if members:
        sql += " AND sensor IN (" + ",".join("?" for _ in members) + ")"
        args.extend(sorted(members))
    elif sensor:
        sql += " AND sensor=?"
        args.append(sensor)
    with closing(connection()) as db:
        return [dict(hour=h,total=total,n_valid=n,sensors=size,reporting_sensors=reporting,mean=total/n if n else None)
                for h,total,n,size,reporting in db.execute(sql+" GROUP BY hour ORDER BY hour",args)]


def slowest_road_label(day, groups):
    """Pool positive five-minute readings within nearest-road labels."""
    with closing(connection()) as db:
        rows = db.execute("SELECT sensor, SUM(total), SUM(n) FROM speeds "
                          "WHERE day=? GROUP BY sensor", (day,))
        by_id = {str(sid): (total, n) for sid, total, n in rows if n}
    ranking = []
    for name, members in groups.items():
        valid = [by_id[sid] for sid in sorted(members) if sid in by_id]
        if valid:
            n = sum(row[1] for row in valid)
            ranking.append(dict(label=name, n_valid=n, sensors=len(valid),
                                mean_mph=sum(row[0] for row in valid) / n))
    return min(ranking, key=lambda x: (x["mean_mph"], x["label"]), default=None)

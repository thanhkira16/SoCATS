"""Build linked panels from one or more non-overlapping six-column chart captures."""
import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
OUTPUT = HERE / "data/benchmark"
STEP = pd.Timedelta(weeks=1)
MARKETS = {"Indonesia", "Malaysia", "Philippines", "Singapore", "Thailand", "Vietnam"}
SPECIAL = {"Indonesia Domestic","Malaysia Domestic","Malaysia Chinese","Singapore Regional"}


def normalized(value):
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def identifier(*parts):
    encoded = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:24]


def build(paths, out):
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.concat([pd.read_csv(p, keep_default_na=False) for p in paths], ignore_index=True)
    raw = raw[["region","country","date_from","ranking","song","artist"]].copy()
    assert set(raw.region) == MARKETS | SPECIAL
    assert raw.country.isin(MARKETS).all()
    raw["date_from"] = pd.to_datetime(raw.date_from)
    assert raw.date_from.dt.dayofweek.eq(4).all()
    raw["title"] = raw.song.map(normalized)
    raw["byline"] = raw.artist.map(normalized)
    assert raw.title.ne("").all() and raw.byline.ne("").all()
    raw["credit_id"] = raw.byline.map(lambda v: identifier("credit",v))
    raw["song_id"] = [identifier("song",a,b) for a,b in zip(raw.title,raw.byline)]
    lookup = raw[["song_id","credit_id","title","byline"]].drop_duplicates()
    assert not lookup.song_id.duplicated().any()
    assert not lookup[["credit_id","byline"]].drop_duplicates().credit_id.duplicated().any()
    lookup.sort_values("song_id").to_csv(out/"entities.csv",index=False)
    calendar, songs, credits = [], [], []
    all_weeks = pd.date_range(raw.date_from.min(),raw.date_from.max(),freq="7D")
    for region,g in raw.groupby("region"):
        k = 20 if region in MARKETS else 10
        country = g.country.unique().item()
        assert region.split()[0] == country
        weeks = {}
        for date,rows in g.groupby("date_from"):
            assert sorted(rows.ranking)==list(range(1,k+1))
            assert rows.song_id.is_unique
            weeks[date]={r.song_id:(r.credit_id,k+1-r.ranking) for r in rows.itertuples()}
        for date in all_weeks:
            valid = all(date+j*STEP in weeks for j in [-3,-2,-1,0,1])
            calendar.append(dict(chart=region,country=country,week=date,depth=k,
                                 observed=int(date in weeks),eligible_origin=int(valid)))
            if not valid:
                continue
            history=[weeks[date-j*STEP] for j in range(4)]
            future=weeks[date+STEP]
            target=date+STEP
            split=("train" if target<=pd.Timestamp("2026-05-01") else
                   "validation" if target<=pd.Timestamp("2026-07-31") else
                   "test" if target<=pd.Timestamp("2026-11-06") else "followup")
            common=dict(chart=region,country=country,depth=k,origin=date,target_week=target,split=split)
            for sid,(aid,current) in sorted(history[0].items()):
                lag={f"score_lag_{j}":w.get(sid,(None,0))[1]/k for j,w in enumerate(history)}
                y=future.get(sid,(None,0))[1]/k
                songs.append(dict(**common,song_id=sid,credit_id=aid,**lag,y_score=y,y_exit=int(y==0)))
            for aid in sorted({a for a,_ in history[0].values()}):
                lag={}
                for j,w in enumerate(history):
                    points=[p for a,p in w.values() if a==aid]
                    lag[f"score_lag_{j}"]=sum(points)/k
                    lag[f"count_lag_{j}"]=len(points)
                    lag[f"best_lag_{j}"]=max(points,default=0)/k
                retained=sum(p for sid,(a,p) in future.items() if a==aid and sid in history[0])/k
                entrant=sum(p for sid,(a,p) in future.items() if a==aid and sid not in history[0])/k
                y=retained+entrant
                credits.append(dict(**common,credit_id=aid,**lag,y_score=y,y_exit=int(y==0),
                                    y_incumbent=retained,y_entrant=entrant))
    for name,rows in [("level1_songs",songs),("level2_credits",credits),("coverage",calendar)]:
        pd.DataFrame(rows).to_csv(out/f"{name}.csv",index=False,float_format="%.8g")
    print(len(raw),len(lookup),lookup.credit_id.nunique(),len(songs),len(credits))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",nargs="+",type=Path)
    parser.add_argument("--out",type=Path,default=OUTPUT)
    args=parser.parse_args()
    build(args.inputs,args.out)

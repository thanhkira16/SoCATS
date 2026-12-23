"""End-to-end chart-only smoke test. No released records or private inputs."""
import tempfile,random
from pathlib import Path
import pandas as pd
from threadpoolctl import threadpool_limits
from build import build,MARKETS,SPECIAL
from history_audit import run
rng=random.Random(42)
with tempfile.TemporaryDirectory() as tmp, threadpool_limits(2):
    root=Path(tmp)
    rows=[]
    for region in sorted(MARKETS|SPECIAL):
        n=20 if region in MARKETS else 10
        for date in pd.date_range('2026-07-03','2026-12-11',freq='7D'):
            for rank,song in enumerate(rng.sample(range(n+6),n),1):
                rows.append([region,region.split()[0],str(date.date()),rank,f'title{song}',f'act{song//2}'])
    raw=root/'toy.csv'
    pd.DataFrame(rows,columns='region country date_from ranking song artist'.split()).to_csv(raw,index=False)
    build([raw],root)
    run(root,True,root)
    t=pd.read_csv(root/'new_threshold.csv')
    assert (t.query("model!='raw'").conflicts==0).all()
    assert t.query("model=='project'").sse.iloc[0]<=t.query("model=='raw'").sse.iloc[0]
    print('PASS synthetic chart audit')

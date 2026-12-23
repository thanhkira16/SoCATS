"""Rebuild history-only comparisons and threshold checks. Run from project root."""
from pathlib import Path
import sys
import pandas as pd, numpy as np
from threadpoolctl import threadpool_limits
import benchmark as m
from temporal_comparisons import score_intervals
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/exit_consistency'))
from portfolio_control import forecasts,project,KEY,PERIODS
out=m.RESULTS/'history_audit'
out.mkdir(exist_ok=True)
def design(panel,cols,train):
    return np.column_stack([panel[m.LAGS],pd.get_dummies(panel.chart,dtype=float)])
def run(folder=m.OUT,new=False,out=out):
    panels=[pd.read_csv(folder/name) for name in ['level1_songs.csv','level2_credits.csv']]
    results,weekly,checks,gaps=[],[],[],[]
    orig=m.design
    m.design=design
    try:
        for start in ([pd.Timestamp('2026-11-27')] if new else [None,*PERIODS]):
            pairs=[]
            for df,unit in zip(panels,['Song','Artist']):
                if start is None:
                    train=df.split.eq('train')
                    parts={k:df.split.eq(k) for k in ['validation','test','followup']}
                else:
                    first=str(start.date())
                    train=df.target_week.lt(first)
                    mask=df.target_week.between(first,"2026-12-11" if new else str((start+pd.Timedelta(weeks=12)).date()))
                    parts={first:mask}
                    pairs.append((df[mask],forecasts(df,train,mask)))
                results.extend(m.evaluate(df,[],unit,train,parts,start is not None,weekly))
            if not pairs:continue
            (s,p),(a,q)=pairs
            j=a.set_index(KEY).index.get_indexer(pd.MultiIndex.from_frame(s[KEY]))
            assert (j>=0).all() and np.all(np.bincount(j)==a.count_lag_0)
            lo=np.ones(len(q));np.minimum.at(lo,j,p)
            gap=q-lo
            y=np.r_[s.y_exit,a.y_exit]
            idx=np.r_[j,np.arange(len(q))]
            for name,(u,v) in {'raw':(p,q),'clip':(p,np.minimum(q,lo)),'project':project(p,q,j)}.items():
                pred=np.r_[u,v]
                for t in [.1,.2,.3,.5]:
                    alert=pred>=t
                    checks.append([first,name,t,len(a),sum((v>=t)&(lo<t)) if name!='project' else sum((v[j]>=t)&(u<t)),len(y),sum(alert!=y),sum((pred-y)**2),sum(alert & (y==0)),sum(~alert & (y==1))])
                for label,b in [('none',gap<=1e-7),('small',(gap>1e-7)&(gap<=.05)),('large',gap>.05)]:
                    ii=b[idx]
                    gaps.append([first,name,label,b.sum(),ii.sum(),sum((pred[ii]-y[ii])**2)])
    finally:m.design=orig
    prefix='new_' if new else ''
    for key,table in [('metrics',pd.DataFrame(results)),('weekly',pd.concat(weekly)),('threshold',pd.DataFrame(checks,columns='start model threshold windows conflicts rows errors sse fp fn'.split())),('gap',pd.DataFrame(gaps,columns='start model band windows rows sse'.split()))]:
        table.to_csv(out/(prefix+key+'.csv'),index=False)
    if not new:score_intervals(pd.concat(weekly)).to_csv(out/'ci.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(2):
        if len(sys.argv)>1:run(Path(sys.argv[1]),True)
        else:run()

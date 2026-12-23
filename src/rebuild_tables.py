"""Reconstruct numerical table inputs from local panels and aggregate evaluations."""
from pathlib import Path
import pandas as pd
import numpy as np
import sys
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'experiments/exit_consistency'))
from scoring import draws
src=root/'data/benchmark'
audit=root/'experiments/exit_consistency/results'
dest=root/'results/history_audit'
def save(n,frame):
    frame.to_csv(dest/f'table_{n}.csv',index=False)
s,a=[pd.read_csv(src/f'{x}.csv') for x in ['level1_songs','level2_credits']]
c=pd.read_csv(src/'coverage.csv')
save(1,c.groupby('chart').agg(depth=('depth','max'),weeks=('observed','sum'),origins=('eligible_origin','sum')).assign(songs=s.groupby('chart').size(),artists=a.groupby('chart').size()).reset_index())
save(2,pd.read_csv(root/'data/feature_dictionary.csv'))
save(3,s.groupby('split').agg(last=('target_week','max'),weeks=('target_week','nunique'),songs=('y_exit','size'),song_exits=('y_exit','sum')).assign(artists=a.groupby('split').size(),artist_exits=a.groupby('split').y_exit.sum()).reset_index())
save(4,pd.read_csv(src/'chart_diagnostics.csv').merge(pd.read_csv(src/'entry_types.csv').pivot(index='chart',columns='entry',values='appearances'),on='chart'))
save(5,pd.read_csv(root/'results/thumbnail_coverage.csv'))
m=pd.read_csv(dest/'metrics.csv')
save(6,m.query("split=='test' and task=='score'"))
v=pd.read_csv(root/'results/video_comparison.csv')
for level in ['Song','Artist']:
    sub=m.query("level==@level and split=='test'").set_index('model')
    np.testing.assert_allclose(v[(v.level==level.lower())&(v.features=='H')][['mae','brier','ap']].values[0],[sub.at['HistGBoost','mae'],sub.at['Logistic','brier'],sub.at['Logistic','ap']],rtol=0,atol=1e-12)
prev=m.query("split=='test' and model=='Chart prevalence'").assign(features='Prevalence')
chart=pd.read_csv(root/'results/exit_chart_score.csv').query("split=='test'").assign(features='Chart + score')
other=pd.concat([prev,chart]).rename(columns={'n':'rows'})
other['level']=other.level.str.lower()
save(7,pd.concat([other[v.columns],v],ignore_index=True))
save(8,pd.concat([m[m.split.str.startswith('20')],pd.read_csv(dest/'new_metrics.csv')]))
seeds=pd.read_csv(audit/'by_seed.csv')
models=['History','Full','Nonlinear','ClipNonlinear','PoolNonlinear','MOVE','LIST','JOINT','PoolMOVE']
z=seeds[seeds.model.isin(models)&seeds.period.isin(['rolling65','test'])&((seeds.study=='cpu')|((seeds.study=='main')&(seeds.epoch==48)&seeds.seed.isin([831,1831,2831])))]
z.to_csv(dest/'audit_seeds.csv',index=False)
f=z.groupby(['period','model'])[['song_brier','credit_brier','brier','song_ap','credit_ap']].mean()
t=f.loc['rolling65'].loc[models].assign(test=f.loc['test'].brier)
w=pd.read_csv(audit/'weekly.csv').query("period=='rolling65'")
w['err']=w.song_sse+w.credit_sse
x=w.pivot(index='week',columns='model',values='err')[models]
count=w.query("model=='Nonlinear'").sort_values('week')
n=(count.songs+count.credits).values
np.testing.assert_allclose(x.sum()/n.sum(),t.brier)
delta=x.sub(x.PoolNonlinear,axis=0)
weights=draws(65)
t['delta']=delta.sum()/n.sum()
t['lo'],t['hi']=np.quantile((weights@delta.values)/(weights@n)[:,None],[.025/8,1-.025/8],axis=0)
save(9,t.reset_index())
print(t.round(6))
r=pd.read_csv(audit/'cpu_ablation.csv').pivot(index='seed',columns='mode',values='brier')
save(10,pd.DataFrame(dict(mean=r.mean(),sd=r.std(),delta=r.mean()-r.full.mean(),wins=r.lt(r.full,axis=0).sum())).reset_index())
for prefix in ['','new_']:
    q=pd.read_csv(dest/(prefix+'threshold.csv')).groupby(['model','threshold']).sum(numeric_only=True)
    q['brier']=q.sse/q.rows
    assert q.loc[['project','clip'],'conflicts'].sum()==0
    q.to_csv(dest/(prefix+'decisions.csv'))
print('verified')

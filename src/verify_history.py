"""Check aggregate tables without access to chart records. Only load trusted joblib files."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
audit=root/'results/history_audit'
def read(name):
    return pd.read_csv(audit/(name+'.csv'))
weights=read('weights')
assert len(weights)==54 and weights.file.is_unique
folder=root/'models/history'
assert set(weights.file)=={p.name for p in folder.glob('*.joblib')}
if '--trusted-models' in sys.argv:
    import joblib
    from threadpoolctl import threadpool_limits
    with threadpool_limits(2):
        x=np.zeros((2,14))
        x[:,4]=1
        x[0,:4]=[.7,.5,.1,0]
        for file in weights.file:
            model=joblib.load(folder/file)
            pred=model.predict_proba(x)[:,1] if hasattr(model,'predict_proba') else model.predict(x)
            assert pred.shape==(2,) and np.isfinite(pred).all()
for prefix,expected in [('',(9007,19407,3860)),('new_',(422,902,178))]:
    w=read(prefix+'weekly')
    g=read(prefix+'gap')
    d=read(prefix+'decisions')
    t=read(prefix+'threshold')
    for name,part in g.groupby('model'):
        sums=d[d.model==name]
        assert (part.windows.sum(),part.rows.sum(),part[part.band!='none'].windows.sum())==expected
        np.testing.assert_allclose(part.sse.sum()/part.rows.sum(),sums.brier)
        if name!='raw':assert sums.conflicts.sum()==0
        assert (sums.fp+sums.fn==sums.errors).all()
        for row in sums.itertuples():
            blocks=t[(t.model==name)&(t.threshold==row.threshold)]
            for key in ('conflicts','errors','fp','fn','rows','windows','sse'):
                np.testing.assert_allclose(blocks[key].sum(),getattr(row,key))
    for (level,split),group in w.groupby(['level','split']):
        result=read(prefix+'metrics')
        result=result[(result.level==level)&(result.split==split)].set_index('model')
        for model,col,metric in [('Persistence','persistence_abs_error','mae'),('HistGBoost','histgboost_abs_error','mae'),('Logistic','logistic_sq_error','brier')]:
            np.testing.assert_allclose(group[col].sum()/group.n.sum(),result.loc[model,metric])
    trees=weights[(weights.model=='Trees')&(weights.period.eq('2026-11-27') if prefix else weights.period.ne('2026-11-27'))]
    np.testing.assert_allclose(np.average(trees.value,weights=trees.evaluated_rows),d[d.model=='raw'].brier)
    if not prefix:
        assert len(set(w[w.split=='test'].target_week)&set(w[w.split.str.startswith('20')].target_week))==12
for level in ['Song','Artist']:
    a=read('table_6').query("level==@level and model=='HistGBoost'").mae.item()
    b=read('table_7').query("features=='H' and level==@level.lower()").mae.item()
    np.testing.assert_allclose(a,b)
print('PASS: history tables, 54 model entries, 65 rolling and 3 later weeks, threshold and gap checks')

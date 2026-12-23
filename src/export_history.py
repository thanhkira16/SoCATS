"""Export history-only estimators. Inputs are local, authorized chart panels."""
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from models import estimators,LAGS
from history_audit import PERIODS, out
from prepare import PARAM

folder=out.parents[1]/'models/history'
folder.mkdir(exist_ok=True)
metrics=pd.read_csv(out/'table_8.csv')
fixed=pd.read_csv(out/'table_6.csv')
records=[]
with threadpool_limits(2):
 for unit,file in [('Song','level1_songs.csv'),('Artist','level2_credits.csv')]:
    for period in ['fixed',*map(lambda t:str(t.date()),PERIODS),'2026-11-27']:
        later=period=='2026-11-27'
        df=pd.read_csv(Path(sys.argv[2 if later else 1])/file)
        charts=pd.get_dummies(df.chart,dtype=float)
        x=np.column_stack([df[LAGS],charts])
        if period=='fixed':
            train=df.split.eq('train')
            test=df.split.eq('test')
            ref=fixed[fixed.level==unit]
            fits={k:v for k,v in estimators().items() if k not in ('HistGBoost','SVR')}
        else:
            train=df.target_week.lt(period)
            last='2026-12-11' if later else str((pd.Timestamp(period)+pd.Timedelta(weeks=12)).date())
            test=df.target_week.between(period,last)
            ref=metrics[(metrics.level==unit)&(metrics.split==period)]
            fits={'HistGBoost':estimators()['HistGBoost'],'Logistic':make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))}
        if period!='fixed':
            fits['Trees']=HistGradientBoostingClassifier(**PARAM)
        for name,model in fits.items():
            binary=name in ['Trees','Logistic']
            y=df.y_exit if binary else df.y_score
            model.fit(x[train],y[train])
            def infer(obj):
                return obj.predict_proba(x[test])[:,1] if binary else np.maximum(0,obj.predict(x[test]))
            pred=infer(model)
            error=np.abs(pred-y[test])
            loss=(error**2).mean() if binary else error.mean()
            if name!='Trees':
                expected=ref.set_index('model').loc[name,'brier' if binary else 'mae']
                np.testing.assert_allclose(loss,expected,atol=1e-12,rtol=0)
            path=folder/(unit.lower()+'_'+period+'_'+name.lower().replace(' ','_')+'.joblib')
            joblib.dump(model,path,compress=3)
            np.testing.assert_allclose(pred,infer(joblib.load(path)),atol=1e-12,rtol=0)
            records.append([path.name,unit,period,name,train.sum(),test.sum(),'brier' if binary else 'mae',loss])
        print(unit,period,len(records),flush=True)
pd.DataFrame(records,columns='file level period model train_rows evaluated_rows metric value'.split()).to_csv(out/'weights.csv',index=False)
(folder/'inputs.txt').write_text('\n'.join(LAGS+list(charts.columns))+'\n',encoding='utf8')

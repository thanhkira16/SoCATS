"""Joint fixed-split audit. Run with the video-comparison environment."""
from video_comparison import video_features
from spotify_comparison import compare, spotify
from benchmark import ROOT, OUT, RESULTS, KEY, linked_songs, panels
source = ROOT / 'data/csv/charts_all_with_missing.csv'
def prepare():
    songs = linked_songs()
    artists = pd.read_csv(OUT / "level2_credits.csv")
    with np.load(OUT / "clip_embeddings.npz") as archive:
        vectors = pd.DataFrame(archive["vectors"].astype(float), index=archive["video_id"])
    cutoff = songs.loc[songs.split.eq("validation"), "target_week"].min()
    (song, st), (artist, at) = panels(songs, artists, vectors, cutoff)
    context = pd.read_csv(OUT / "enriched_artist.csv",
                          usecols=lambda c: c in KEY or c.startswith("uploader_"))
    artist = artist.merge(context, on=KEY, how="left", validate="one_to_one")
    s = spotify(song, source)
    means = s.groupby([song[k] for k in KEY]).mean()
    a = artist[KEY].join(means, on=KEY, validate="one_to_one")[s.columns]
    print(a.isna().groupby(artist.split).sum().to_string())
    return song, artist, s, a, st, at
from benchmark import design, evaluate
from temporal_comparisons import score_intervals
from threadpoolctl import threadpool_limits
import pandas as pd
import numpy as np
import importlib.metadata as md

dest = RESULTS / 'paired_audit'
dest.mkdir(exist_ok=True)


def boot_ap(y, p, week, freq):
    # Weighted AP over whole resampled weeks, collapsing tied thresholds.
    order = np.argsort(-p)
    end = np.r_[np.diff(p[order]) != 0, True]
    draws = []
    for block in np.array_split(freq, 50):
        w = block[:,week[order]]
        pos = (w*y[order]).cumsum(1)[:,end]
        den = w.cumsum(1)[:,end]
        precision = pos / np.maximum(den, 1)
        draws.append((precision*np.diff(pos,axis=1,prepend=0)).sum(1)/pos[:,-1])
    return np.concatenate(draws)


def run():
    song, artist, s, a, st, at = prepare()
    v, av = video_features(song, artist, source)
    fixed, weekly, intervals, totals = [], [], [], []
    for panel, sp, cols, level, video in [(song,s,st,'song',v),(artist,a,at,'artist',av)]:
        train, test = panel.split.eq('train'), panel.split.eq('test')
        x0 = design(panel,cols,train)
        parts = {k:panel.split.eq(k) for k in ['validation','test','followup']}
        fixed.extend(evaluate(panel,cols,level.title(),train,parts,False,weekly))
        unit=level.title()
        f = pd.DataFrame(fixed)
        f.to_csv(dest/'fixed.csv',index=False)
        print(f.query("split=='test' and model=='HistGBoost'"),flush=True)
        y = panel.loc[test,'y_exit'].to_numpy()
        z = panel.loc[test,'y_score'].to_numpy()
        weeks, w = np.unique(panel.loc[test,'target_week'],return_inverse=True)
        assert len(weeks)==14 and np.all(np.diff(pd.to_datetime(weeks))==pd.Timedelta(days=7))
        idx=(np.random.default_rng(42).integers(14,size=(10000,5,1))+np.arange(3))%14
        freq=np.eye(14)[idx.reshape(10000,-1)[:,:14]].sum(1)
        count=np.bincount(w)
        draws={}
        def audit(name,x,score,prob):
            if name=='H+T':
                np.testing.assert_array_equal(x,x0)
            ae=np.bincount(w,weights=abs(z-score))
            se=np.bincount(w,weights=(y-prob)**2)
            totals.extend(zip([level]*14,[name]*14,weeks,count,ae,se))
            ap=boot_ap(y,prob,w,np.vstack([np.ones(14),freq]))
            draws[name]=np.column_stack([(freq@ae)/(freq@count),(freq@se)/(freq@count),ap[1:]])
            from sklearn.metrics import average_precision_score
            np.testing.assert_allclose(ap[0],average_precision_score(y,prob))
        grid=compare(panel,sp,cols,level,video=video,audit=audit).set_index('features')
        old=pd.read_csv(RESULTS/'video_comparison.csv').query('level==@level').set_index('features')
        pd.testing.assert_frame_equal(grid,old,atol=1e-12,rtol=0)
        np.testing.assert_allclose(grid.loc['H+T','mae'],f.query("split=='test' and level==@unit and model=='HistGBoost'").mae.iloc[0],atol=1e-12,rtol=0)
        for name, samples in draws.items():
            refs=['','H']+([name[:-2]] if name.endswith('+V') else [])+(['H+D'] if name=='H+V' else [])
            for ref in dict.fromkeys(refs):
                if ref==name: continue
                bounds=np.quantile(samples-(draws[ref] if ref else 0),[.025,.975],axis=0)
                for j,m in enumerate(['mae','brier','ap']):
                    intervals.append((level,name,ref,m,grid.loc[name,m]-(grid.loc[ref,m] if ref else 0),*bounds[:,j]))
    pd.DataFrame(intervals,columns=['level','features','reference','metric','estimate','lower','upper']).to_csv(dest/'intervals.csv',index=False)
    pd.DataFrame(totals,columns=['level','features','week','n','abs_error','sq_error']).to_csv(dest/'weekly.csv',index=False)
    weekly=pd.concat(weekly,ignore_index=True)
    weekly.to_csv(dest/'fixed_weekly.csv',index=False)
    score_intervals(weekly).to_csv(dest/'fixed_intervals.csv',index=False)
    (dest/'environment.txt').write_text('\n'.join(k+'=='+md.version(k) for k in ['numpy','pandas','scikit-learn','scipy','lightgbm','catboost','xgboost','threadpoolctl']))


if __name__=='__main__':
    with threadpool_limits(2):
        run()

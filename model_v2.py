"""Forecast comparison for the fixed DSA210 snapshot. Run with python model_v2.py."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from threadpoolctl import threadpool_limits
from travel import compare

ROOT = Path(__file__).resolve().parent

def build(s):
    prev = s.shift(1)
    dow = (s.index-1)%7
    v1 = pd.DataFrame(dict(previous=prev, last_week=s.shift(7),
                           recent=prev.rolling(7).mean(), weekend=(dow>=5).astype(int)))
    v2 = v1.copy()
    for n in (14,30):
        v2[f'mean{n}'] = prev.rolling(n,min_periods=7).mean()
    v2['spread'] = prev.rolling(7).std()
    v2['median'] = prev.rolling(7).median()
    for i in range(7):
        v2[f'day{i}'] = (dow==i).astype(int)
    # Annual phase anchored to the first observation, without an exact date column.
    phase = 2*np.pi*(s.index-1)/365.25
    v2['sin_year'],v2['cos_year'] = np.sin(phase),np.cos(phase)
    # Treat self-reported trip dates as if the itinerary was known the night before.
    trips = compare(s)[0]
    v2['trip'] = s.index.isin(trips['US exchange'].index.union(trips['London'].index)).astype(int)
    idx = v1.assign(target=s).dropna().index
    assert v2.loc[idx].notna().all().all()
    return v1.loc[idx],v2.loc[idx],s.loc[idx]

def scores(y,p):
    return [mean_absolute_error(y,p),root_mean_squared_error(y,p),r2_score(y,p)]

def run(original=None):
    s=pd.read_csv(ROOT/'data/steps.csv').set_index('day').steps
    x,z,y=build(s)
    split=len(y)-168
    assert split==656 and y.index[split]==674
    candidates={
        'Ridge':make_pipeline(StandardScaler(),Ridge(alpha=50)),
        'KNN':make_pipeline(StandardScaler(),KNeighborsRegressor(n_neighbors=25)),
        'Gradient boosting':GradientBoostingRegressor(loss='absolute_error',n_estimators=100,max_depth=2,learning_rate=.05,random_state=210),
        'Random forest':RandomForestRegressor(n_estimators=300,min_samples_leaf=10,random_state=210)}
    def predict(model,X,end,n):
        return clone(model).fit(X.iloc[:end],y.iloc[:end]).predict(X.iloc[end:end+n])
    results={}
    for name,model in {'V1':LinearRegression(),**candidates}.items():
        results[name]=[mean_absolute_error(y.iloc[e:e+70],predict(model,x if name=='V1' else z,e,70))
                       for e in range(split-280,split,70)]
    winner=min(candidates,key=lambda k:np.mean(results[k]))
    target=y.iloc[split:]
    p1=predict(LinearRegression(),x,split,168)
    p2=predict(candidates[winner],z,split,168)
    no_trip=predict(candidates[winner],z.drop(columns='trip'),split,168)
    if original is None:
        original=json.JSONDecoder().raw_decode((ROOT/'dashboard.html').read_text().split('const data=')[1])[0]
    assert np.allclose(original['forecasts']['Linear regression'],p1,atol=.0001,rtol=0)
    df=pd.DataFrame(dict(actual=target,v1=p1,v2=p2,v2_without_trip=no_trip))
    df.to_csv(ROOT/'data'/'forecasts.csv',float_format='%.6f')
    # Resample paired errors in blocks of seven consecutive calendar days.
    diff=(abs(target-p1)-abs(target-p2)).to_numpy()
    rng=np.random.default_rng(210)
    windows=np.lib.stride_tricks.sliding_window_view(diff,7)
    draws=windows[rng.integers(len(windows),size=(10000,24))].mean(axis=(1,2))
    report={'winner':winner,'folds':results,'interval':np.percentile(draws,[2.5,97.5]).tolist(),
            'metrics':{k:scores(target,df[k]) for k in ['v1','v2','v2_without_trip']}}
    (ROOT/'data'/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(pd.DataFrame(results).mean(),report)
    for mask in (target>=10000,target<10000,z.trip.loc[target.index]==1,z.trip.loc[target.index]==0):
        print(mask.sum(),df.loc[mask].sub(target[mask],axis=0).abs().mean().round(2).to_dict())
    print('V2 closer',sum(diff>0))
    for file in ['index','dashboard']:
        template=ROOT/f'{file}.template.html'
        if template.exists():
            payload=dict(original,comparison=report,v2=p2.round(4).tolist(),noTrip=no_trip.round(4).tolist())
            (ROOT/f'{file}.html').write_text(template.read_text().replace('__V2__' if file=='index' else '__DATA__',json.dumps(payload)))
if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()

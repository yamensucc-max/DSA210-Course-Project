"""Reproduce the DSA210 results from the public table."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

root = Path(__file__).resolve().parent
(root/'figures').mkdir(exist_ok=True)
df = pd.read_csv(root/'data'/'steps.csv').set_index('day')
s = df.steps
assert np.array_equal(s.index, np.arange(1,len(s)+1))
names = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
assert df.weekday.tolist() == [names[i%7] for i in range(len(s))]
print(s.describe(), 'Total',s.sum())
# Retain the original day positions so excluded dates do not shift the weeks.
weeks = s.groupby((s.index-1)//7)
matrix = df.assign(week=(s.index-1)//7).pivot(index='week',columns='weekday',values='steps')[names].dropna()
gap = matrix.iloc[:,:5].mean(axis=1)-matrix.iloc[:,5:].mean(axis=1)
print('Complete weeks, weekday, weekend, gap, positive weeks:',len(gap),
      matrix.iloc[:,:5].to_numpy().mean(),matrix.iloc[:,5:].to_numpy().mean(),gap.mean(),(gap>0).sum())
# Resample consecutive weeks in blocks. Do not bridge an excluded week.
rng = np.random.default_rng(210)
for b in [2,4,8]:
    blocks = np.array([gap.loc[i:i+b-1].values for i in gap.index if i+b-1 in gap.index and len(gap.loc[i:i+b-1])==b])
    draws = rng.integers(len(blocks),size=(10000,int(np.ceil(len(gap)/b))))
    means = blocks[draws].reshape(10000,-1)[:,:len(gap)].mean(axis=1)
    print('Block length and percentile interval',b,np.percentile(means,[2.5,97.5]))
print(matrix.mean())
# Predict one day ahead with observations available by the preceding evening.
x = pd.DataFrame({'previous':s.shift(1),'last_week':s.shift(7),'recent':s.shift(1).rolling(7).mean(),
                  'weekend':df.weekday.isin(names[5:]).astype(int)})
d = x.assign(target=s).dropna()
train,test = d.iloc[:-168],d.iloc[-168:]
model = LinearRegression().fit(train[x.columns],train.target)
predictions = {'Training median':np.full(len(test),train.target.median()),
               'Previous day':test.previous,'7-day mean':test.recent,'Linear regression':model.predict(test[x.columns])}
print('Training and test sizes',len(train),len(test),test.index.min(),test.index.max())
for label, pred in predictions.items():
    print(label,mean_absolute_error(test.target,pred))

ink,green,orange = '#152D45','#087D77','#BD542A'
plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
fig,axes=plt.subplots(2,1,figsize=(11,6.6),layout='constrained',height_ratios=[1,1.15])
for ax in axes:
    ax.grid(axis='y',color='#E2E9ED')
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
ax=axes[0]
avg=matrix.mean()
ax.bar([n[:3] for n in names],avg,color=[green]*5+[orange]*2,width=.63)
for i,v in enumerate(avg):
    ax.text(i,v+230,f'{v:,.0f}',ha='center',weight='bold')
ax.set(ylim=(0,9700),ylabel='Mean steps per day')
ax.set_title(f'My walking week  /  {len(gap)} complete weeks',loc='left',weight='bold',fontsize=15)
ax=axes[1]
ax.bar(gap.index+1,gap,width=.86,color=np.where(gap>0,green,orange))
ax.axhline(0,color=ink,lw=.8)
ax.set_title('When did I walk more?   Above zero = weekdays, below zero = weekends',loc='left',weight='bold',pad=10)
ax.set(xlabel='Week of observation',ylabel='Weekday minus weekend\nsteps per day',xlim=(0,122))
fig.savefig(root/'figures'/'weekly.png',dpi=170,bbox_inches='tight')

# Exploratory follow-up on the same test period. Use fixed settings, no test tuning.
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
import json
forest = RandomForestRegressor(n_estimators=300, min_samples_leaf=10, random_state=210)
forest.fit(train[x.columns], train.target)
predictions['Random forest'] = forest.predict(test[x.columns])
scores = pd.DataFrame({
    label: [mean_absolute_error(test.target,p), root_mean_squared_error(test.target,p)]
    for label,p in predictions.items()
}, index=['MAE','RMSE']).T.sort_values('MAE')
print(scores.round(2))
high = test.target >= 10000
for label,p in predictions.items():
    err = abs(test.target - p)
    print(label, int(high.sum()), err[high].mean(), err[~high].mean(), sum(p[high]<10000))
print('Goal days', (s>=10000).sum())
fig,ax = plt.subplots(figsize=(10,4.2),layout='constrained')
ax.plot(test.index,test.target,color=ink,linewidth=1.2,label='Recorded')
ax.plot(test.index,predictions['Linear regression'],color=orange,linewidth=1.8,label='Linear regression')
ax.fill_between(test.index,10000,test.target,where=high,interpolate=True,color=green,alpha=.2)
ax.axhline(10000,ls=':',color=green,label='10,000 steps')
ax.set(xlabel='Day of observation',ylabel='Steps',xlim=(test.index.min(),test.index.max()),ylim=(0, test.target.max()*1.15))
ax.set_title('One-day forecasts over the last 168 eligible days',loc='left',weight='bold')
ax.legend(frameon=False,ncol=3,loc='upper left')
ax.grid(axis='y',alpha=.2)
fig.savefig(root/'figures'/'forecast.png',dpi=150)
from travel import compare
groups, _ = compare(s)
from clusters import fit_profiles, draw_profiles
profiles, scores_k, stability = fit_profiles(s)
assert len(profiles)==824 and max(scores_k,key=scores_k.get)==2
draw_profiles(profiles,scores_k,groups,root)
profiles.to_csv(root/'data'/'profiles.csv',float_format='%.2f')
payload = dict(profiles=json.loads(profiles.group.reindex(s.index).to_json(orient='values')),trips={name: [int(day) for day in days.index] for name,days in groups.items()}, steps=json.loads(s.to_json(orient='values')), start=int(test.index[0]),
               forecasts={k:np.asarray(v).round(4).tolist() for k,v in predictions.items()})
template = root/'dashboard.template.html'
if template.exists():
    (root/'dashboard.html').write_text(template.read_text(encoding='utf8').replace('__DATA__',json.dumps(payload)),encoding='utf8')

"""Compare the two self-reported trips using the public day index."""
from pathlib import Path
import pandas as pd
import numpy as np

def compare(s):
    # Boundaries are the four international travel days, excluded from all groups.
    us_start, us_end, uk_start, uk_end = 510,626,713,741
    year = s.loc[494:841].dropna()
    usa = year.loc[us_start+1:us_end-1]
    london = year.loc[uk_start+1:uk_end-1]
    other = year.drop([us_start,us_end,uk_start,uk_end]).drop(usa.index).drop(london.index)
    assert len(other)+len(usa)+len(london)==len(year)-4
    groups = {'Other 2026 days':other,'US exchange':usa,'London':london}
    # A 52-week shift preserves weekday and approximate season.
    # Restrict to the Samsung portion of the exchange for a same-phone comparison.
    early = usa.loc[:576]
    prior = s.loc[early.index-364]
    # Average the same weekdays four weeks before and after each London observation.
    near = (s.loc[london.index-28].to_numpy()+s.loc[london.index+28].to_numpy())/2
    assert prior.notna().all() and np.isfinite(near).all()
    checks = {'US, Samsung only':(early.to_numpy(),prior.to_numpy()),
              'London, iPhone only':(london.to_numpy(),near)}
    return groups,checks

def summary(groups):
    rows = {}
    for label,v in groups.items():
        weekend = (v.index-1)%7>=5
        rows[label] = [len(v),v.mean(),v.median(),int((v>=10000).sum()),v[~weekend].mean(),v[weekend].mean()]
    return pd.DataFrame.from_dict(rows,orient='index',columns=['Days','Mean','Median','10k+','Weekday','Weekend'])

if __name__=='__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(__file__).resolve().parent
    s=pd.read_csv(root/'data'/'steps.csv').set_index('day').steps
    groups,checks=compare(s)
    print(summary(groups).round(2).to_string())
    for label,(a,b) in checks.items():
        print(label,len(a),a.mean(),b.mean(),(a-b).mean(),sum(a>b))
    print('US after switch',groups['US exchange'].loc[579:].mean())
    fig,ax=plt.subplots(figsize=(10,3.5),layout='constrained')
    for i,(name,v) in enumerate(groups.items()):
        y=2-i
        color=['#324f69','#087d77','#b84925'][i]
        ax.scatter(v,np.full(len(v),y)+np.random.default_rng(210+i).uniform(-.19,.19,len(v)),s=16,color=color,alpha=.35,linewidths=0)
        ax.scatter(v.mean(),y,marker='D',s=140,color=color,edgecolors='white',linewidths=1.6)
        ax.text(23800,y,f'{v.mean():,.0f}',ha='right',va='center',weight='bold',color=color)
    ax.set_yticks([2,1,0],[f'{k} ({len(v)})' for k,v in groups.items()])
    ax.set(xlim=(0,24200),ylim=(-.46,2.55),xlabel='Recorded steps per day')
    ax.set_title('Walking during two trips in 2026',loc='left',weight='bold',fontsize=16,pad=22)
    ax.text(0,1.02,'Each dot is one day. Diamonds and numbers show the mean.',transform=ax.transAxes,color='#42596c')
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#e0e6eb')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7)
    (root/'figures').mkdir(exist_ok=True)
    fig.savefig(root/'figures'/'travel.png',dpi=145)

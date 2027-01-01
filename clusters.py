"""Explore walking patterns using current activity and recent history."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from travel import compare

def fit_profiles(s):
    features=pd.DataFrame({'today':s,'previous_week':s.shift(1).rolling(7).mean()}).dropna()
    scaler=StandardScaler()
    X=scaler.fit_transform(features)
    models={}
    scores={}
    with threadpool_limits(limits=1):
        for k in range(2,7):
            model=KMeans(n_clusters=k,n_init=50,random_state=210).fit(X)
            models[k]=model
            scores[k]=silhouette_score(X,model.labels_)
        k=max(scores,key=scores.get)
        best=models[k]
        order=np.argsort(best.cluster_centers_[:,0])
        features['group']=np.argsort(order)[best.labels_]+1
        stability=[adjusted_rand_score(best.labels_,KMeans(n_clusters=k,n_init=10,random_state=i).fit_predict(X)) for i in range(10)]
    return features,scores,stability

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    s=pd.read_csv(root/'data'/'steps.csv').set_index('day').steps
    f,scores,stability=fit_profiles(s)
    print(scores, min(stability),len(f))
    print(f.groupby('group').agg({'today':['size','mean'],'previous_week':'mean'}))
    for name,v in compare(s)[0].items():
        print(name,f.group.reindex(v.index).value_counts().sort_index())

def draw_profiles(f, scores, groups, root):
    import matplotlib.pyplot as plt
    fig,(ax,bars)=plt.subplots(1,2,figsize=(11,4.6),gridspec_kw={'width_ratios':[1.45,1]},layout='constrained')
    colors=['#8397b1','#00776d']
    for (i,d),color,label in zip(f.groupby('group'),colors,['Lower activity','Higher activity']):
        ax.scatter(d.previous_week,d.today,s=13,color=color,alpha=.55,edgecolors='none',label=label)
        ax.scatter(d.previous_week.mean(),d.today.mean(),marker='D',color=color,s=110,edgecolor='white',linewidth=1.7)
    ax.set(xlabel='Mean steps over the preceding seven days',ylabel='Steps today',ylim=(0,26000))
    ax.legend(loc='upper left',ncol=2,frameon=False,fontsize=9)
    ax.set_title('Two patterns across 824 days',loc='left',weight='bold')
    for i,(name,v) in enumerate(groups.items()):
        labels=f.group.reindex(v.index).dropna()
        n=(labels==2).sum()
        pct=100*n/len(labels)
        y=i*1.3
        bars.barh(y,100,color='#edf1f4',height=.38)
        bars.barh(y,pct,color=colors[1],height=.38)
        bars.text(0,y+.31,name,weight='bold')
        bars.text(100,y+.31,f'{pct:.1f}%',ha='right',weight='bold',color=colors[1])
        bars.text(0,y-.45,f'{n} of {len(labels)} eligible days',fontsize=10)
    bars.set(xlim=(0,100),ylim=(-.7,3.6))
    bars.set_title('Share in the higher group',loc='left',weight='bold')
    bars.axis('off')
    ax.grid(alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    fig.savefig(root/'figures'/'clusters.png',dpi=140)
    plt.close(fig)

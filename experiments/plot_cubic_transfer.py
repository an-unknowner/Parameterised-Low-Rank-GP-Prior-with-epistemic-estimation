"""Plot the results of experiments.cubic_transfer."""
from pathlib import Path
import torch as t
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path('outputs/cubic_transfer')
df=pd.read_csv(out/'scores.csv')
assert len(df)==96 and not df.duplicated(['seed','method','region','n']).any()
assert df.CE.isna().equals(df.method=='NF') and df.RMSE.notna().all()
colors=dict(PriorGP='#007486',PACOH='#d75825',NF='#7952ad',RBFGP='#475569')
titles=['Inside training range   |x| ≤ 1','Outside training range   1 < |x| ≤ 2']
fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
for col,region in enumerate(['inside_train','outside_train']):
    for row,key in enumerate(['RMSE','CE']):
        ax=axes[row,col]
        for (name,c),mark in zip(colors.items(),'os^D'):
            if name=='NF' and row:
                continue
            s=df[(df.region==region)&(df.method==name)].groupby('n')[key].mean()
            ax.plot(s.index,s,marker=mark,color=c,label=name,ms=5)
        ax.set(xticks=[4,8,16,32],ylabel=key)
        if row:
            ax.set(xlabel='Sequential observations',ylim=(0,.51))
        else:
            ax.set(title=titles[col],yscale='log')
        ax.grid(alpha=.22)
axes[0,0].legend(fontsize=8)
fig.suptitle('Train [-1, 1]   /   Online [-2, 2]   /   SN off   /   Three-seed mean   /   RMSE on log scale')
fig.savefig(out/'metrics.png',dpi=180)
(xx,yy,f),curves=t.load(out/'example.pt',weights_only=True)
u=t.linspace(-2,2,201,dtype=t.float64)
f=f.flatten()
fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True,sharey=True,layout='constrained')
for ax,(name,(m,s)) in zip(axes.flat,curves.items()):
    for limit in [-1,1]:
        ax.axvline(limit,color='#999999',ls=':',lw=1)
    if s is not None:
        ax.fill_between(u,m-1.645*s,m+1.645*s,color=colors[name],alpha=.2,label='90% latent interval')
    ax.plot(u,m,color=colors[name],lw=2,label='Prediction')
    ax.plot(u,f,'k--',lw=1.2,label='Truth')
    ax.scatter(xx,yy,c='k',s=12,label='Observations')
    err=(m-f).square()
    ax.set_title(f'{name}    RMSE {err.mean().sqrt():.4f}')
    ax.text(.97,.05,f'Inside {err[u.abs()<=1].mean().sqrt():.4f}   Outside {err[u.abs()>1].mean().sqrt():.4f}',ha='right',transform=ax.transAxes,fontsize=9)
    ax.set(xticks=range(-2,3),xlim=(-2,2))
    ax.grid(alpha=.15)
axes[0,0].legend(fontsize=8)
fig.suptitle('Train [-1, 1]   /   16 observations from [-2, 2]   /   SN off   /   Single task, full-range RMSE')
fig.savefig(out/'epistemic.png',dpi=180)
print(pd.read_csv(out/'summary.csv').query('n==32')[['region','method','RMSE','CE']].round(5))

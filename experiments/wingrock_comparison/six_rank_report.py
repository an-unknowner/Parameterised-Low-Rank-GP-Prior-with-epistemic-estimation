from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[2]/'outputs/wingrock_comparison/six_sn64'
out=root/'ranks'
out.mkdir(exist_ok=True)
methods=['Prior GP','PACOH-GP']
metrics=['Trajectory RMSE','Trajectory CE','Grid RMSE','Grid CE']
regions=['Inside R','Outside R']
ranks=[4,6,8,12]
counts=[5,10,20,50,100,200]
def folder(r):
    return root if r==4 else root/f'rank{r}'
def load(file):
    return pd.concat([pd.read_csv(folder(r)/file).assign(rank_id=r) for r in ranks],ignore_index=True)
df=load('summary.csv')
df.loc[~df.method.isin(methods),'rank_id']=0
df.to_csv(out/'all.csv',index=False)
a=df[df.rank_id>0]
keys=['method','region','N','start']
assert len(a)==192 and not a.duplicated(keys+['rank_id']).any()
assert (a[metrics]>0).all().all() and np.isfinite(a[metrics]).all().all()
norms=load('norms.csv')
assert len(norms)==480 and (norms.max_norm<=norms.limit+1e-5).all()
norms.to_csv(out/'norms.csv',index=False)
ratio=a.set_index(keys+['rank_id'])[metrics].div(a[a.rank_id==4].set_index(keys)[metrics]).reset_index()
def score(t):
    g=t.groupby(['method','rank_id'])[metrics].agg(lambda x:np.exp(np.log(x).mean()))
    g['score']=np.exp(np.log(g).mean(axis=1))
    return g
s=score(ratio[ratio.start==51])
s['full']=score(ratio[ratio.start==1]).score
s['N200']=score(ratio[(ratio.start==51)&(ratio.N==200)]).score
for r in regions:
    s[r]=score(ratio[(ratio.start==51)&(ratio.region==r)]).score
s.to_csv(out/'scores.csv')
print(s.round(4).to_string())
print('common',np.exp(np.log(s.score).groupby(level=1).mean()))
best=s.score.groupby(level=0).idxmin().to_dict()
late=a[a.start==51]
print(late[late.N==200].round(5).to_string(index=False))
for start in [1,51]:
    fig,axes=plt.subplots(4,4,figsize=(16,12),layout='constrained')
    for i,(method,region) in enumerate([(m,r) for m in methods for r in regions]):
        for j,metric in enumerate(metrics):
            ax=axes[i,j]
            for rank,c in zip(ranks,['#697481','#008678','#3460c3','#dc651b']):
                z=a[(a.start==start)&(a.region==region)&(a.method==method)&(a.rank_id==rank)].sort_values('N')
                ax.plot(z.N,z[metric],marker='o',ms=4,color=c,label=f'Rank {rank}')
            ax.set(xscale='log',xticks=counts,xticklabels=counts)
            if j%2==0:ax.set_yscale('log')
            if i==0:ax.set_title(metric)
            if i==3:ax.set_xlabel('Training trajectories')
            if j==0:ax.set_ylabel(method+'  /  '+region)
            ax.grid(alpha=.2)
    fig.suptitle(f'Wingrock  |  width 64, SN 4/2  |  steps {start}–300  |  lower is better')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=4)
    fig.savefig(out/f'rank{start}.png',dpi=155)
    plt.close(fig)
trace=load('trajectory.csv')
fig,axes=plt.subplots(2,2,figsize=(13,7),layout='constrained')
for i,m in enumerate(methods):
    for j,r in enumerate(regions):
        ax=axes[i,j]
        for k,color in zip(ranks,['#697481','#008678','#3460c3','#dc651b']):
            z=trace[(trace.method==m)&(trace.region==r)&(trace.N==200)&(trace.rank_id==k)&(trace.step>=51)]
            assert len(z)==250
            ax.plot(z.step,z['mean']-z.truth,color=color,lw=1.2,label=f'Rank {k}')
        ax.set(title=m+'  /  '+r,xlabel='Online step',ylabel='Prediction error (deg/s²)')
        ax.grid(alpha=.2)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=4)
fig.savefig(out/'errors.png',dpi=160)
plt.close(fig)
html="""<!doctype html><meta charset="utf-8"><title>Wingrock 特征秩选择</title><style>body{font:16px/1.7 system-ui;color:#153550;max-width:1300px;margin:35px auto;padding:0 3%}img{width:100%}table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%}th,td{padding:6px;border:1px solid #dae3ec;text-align:right}h2{border-top:2px solid teal;padding-top:14px}a{color:teal}</style>
<h1>Wingrock 特征秩选择 · 宽度 64，SN 4/2</h1>
<p>六项独立拉偏，200 × 750 点，按前 N 条训练，3000 步。PACOH 使用 10 个等权粒子。沿用同一对镜像测试轨迹和训练种子 101。选型使用了测试结果，独立任务上的泛化仍需验证。</p>"""
html+='<h2>按方法推荐</h2>'+ ' · '.join(f'{m} 选秩 {k}' for m,k in best.values())
html+='<p>以各自秩 4 为基准，逐项计算误差比。score 为第 51–300 步四项指标、两个区域和六档训练样本量共 48 个比值的几何平均，越低越好。full 包含最初 50 步，N200 只计 200 条。最后两列按区域计算。</p>'+s.round(4).to_html()
html+='<h2>学习曲线</h2><img src="rank51.png"><details><summary>含前 50 步</summary><img src="rank1.png"></details><h2>200 条训练轨迹下的预测误差</h2><img src="errors.png">'
for r in regions:
    html+='<h2>'+r+' · N=200 · 第 51–300 步</h2>'+df[(df.N==200)&(df.start==51)&(df.region==r)][['method','rank_id']+metrics].round(5).to_html(index=False)
html+='<p>表中 0 表示沿用 RBF GP 与 NF 基线，未参与特征秩选择。</p>'
for k in ranks:
    path='..' if k==4 else f'../rank{k}'
    html+=f'<p>秩 {k} 的轨迹预测： '+ ' · '.join(f'<a href="{path}/trace{n}.png">N={n}</a>' for n in counts)+'</p>'
(out/'report.html').write_text(html,encoding='utf8')


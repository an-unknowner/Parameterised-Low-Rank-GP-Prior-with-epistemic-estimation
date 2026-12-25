from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parents[2]/'outputs/wingrock_comparison'
gp=out/'wingrock_500_full'
nf=out/'neural_fly_500x750'
table=pd.read_csv(gp/'summary.csv')
table=table[(table.steps.isin([1000,2000,3000])) | (table.method=='RBF GP')]
new=json.loads((nf/'summary.json').read_text())
table=pd.concat([table,pd.DataFrame([new]).reindex(columns=table.columns)],ignore_index=True)
table.to_csv(out/'summary.csv',index=False)
series=[pd.read_csv(gp/'prior_gp_trajectory.csv'),pd.read_csv(gp/'rbf_gp_trajectory.csv'),
        pd.read_csv(nf/'trajectory_01.csv')]
base=series[0]
for frame in series[1:]:
    assert np.allclose(frame.time,base.time) and np.allclose(frame.truth,base.truth)
fig,ax=plt.subplots(figsize=(7,3))
ax.plot(base.time,base.truth,'k-',label='Truth',linewidth=1.1)
for frame,name,color,style in zip(series,['Prior GP (1000 steps)','RBF GP','Neural-Fly'],
                                  ['#0072B2','#D55E00','#009E73'],['--','-.',':']):
    ax.plot(frame.time,frame['mean'],style,color=color,label=name,linewidth=1.1)
    if 'variance' in frame:
        width=1.96*np.sqrt(frame.variance)
        ax.fill_between(frame.time,frame['mean']-width,frame['mean']+width,color=color,alpha=.15)
ax.set(xlabel='Time (s)',ylabel='Roll acceleration term (deg/s²)')
ax.legend(frameon=False,ncol=2)
fig.tight_layout()
fig.savefig(out/'trajectory_comparison.pdf')
fig.savefig(out/'trajectory_comparison.png',dpi=600)
(out/'report.html').write_text('<meta charset="utf-8"><h1>Wingrock · 500 × 750</h1><p>原50条测试轨迹逐点预测后更新。Neural-Fly每轨迹16点局部适应，其余点用于特征训练，每轮遍历500条轨迹，共3轮。GP使用历史全批量数据。Neural-Fly提供点预测。</p>'+table.round(6).fillna('').to_html(index=False)+'<img width="750" src="trajectory_comparison.png">',encoding='utf-8')


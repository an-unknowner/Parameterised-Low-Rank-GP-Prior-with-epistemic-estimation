"""Rank 6 B, equal-weight PACOH. Replay saved predictions without fitting."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import ndtri

root = Path(__file__).resolve().parent / "outputs"
out = root / "rank6_B_four"
out.mkdir(exist_ok=True)
gp = root / "rates_pwm3_gap5_mlp40x50x40x30_init05I_nohyper_p10_rank6_steps2000_sn2"
keys = ["state","axis","frame"]
saved = pd.read_csv(gp/"process_q/online_predictions.csv")
rbf = pd.read_csv(root/"rank6_rbf/rbf_online.csv").set_index(keys, verify_integrity=True).sort_index()
nf = pd.read_csv(root/"neural_fly_rank6_steps2000/process_q_with_forgetting/predictions.csv").set_index(keys,verify_integrity=True).sort_index()
methods = {"PriorGP": "#b95321", "PACOH": "#007b74", "NF-RLS": "#365eb7", "RBFGP": "#84479d"}
tables = {}
for name in methods:
    if name == "NF-RLS":
        table = nf.rename(columns={"Measured":"truth","NF-RLS (λ=0.95)":"online"})[["truth","online"]]
    elif name == "RBFGP":
        table = rbf.rename(columns={"mean":"online"}).copy()
        margin = ndtri(.975)*table["std"]
        table["lower"] = table.online-margin
        table["upper"] = table.online+margin
    else:
        table = saved[saved.method==name].set_index(keys,verify_integrity=True).sort_index()
        table = table[["truth","online","lower","upper"]]
    pd.testing.assert_index_equal(table.index, rbf.index)
    np.testing.assert_allclose(table.truth,rbf.truth)
    assert np.isfinite(table.to_numpy()).all()
    tables[name] = table
errors = pd.DataFrame({name:table.online-table.truth for name,table in tables.items()})
scores = errors.pow(2).groupby(level=[0,1]).mean().pow(.5)
scores.to_csv(out/"rmse.csv")
for group in (scores.loc[range(7)].groupby(level="axis").mean(),scores.loc[7],scores.loc[0]):
    print(group.T.assign(avg=group.mean()).round(5).to_string())

plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,
                     "axes.spines.top":False,"axes.spines.right":False,"font.size":10})
for state, window in [(0,(24,26.45)),(7,(58,63))]:
    end = tables["PACOH"].loc[state,"x"].index.max()/20
    for zoom in (False,True):
        start,stop = window if zoom else (0,end)
        fig,axes=plt.subplots(3,4,figsize=(16,8.4),sharex=True,sharey="row")
        fig.subplots_adjust(left=.055,right=.985,top=.84,bottom=.09,hspace=.32,wspace=.09)
        title = "已见工况 · State 0" if state==0 else "未见工况 · State 7"
        label = "局部放大" if zoom else "测试全程"
        fig.text(.055,.946,f"{title}    /    {label}    {start:g}–{stop:g} s",fontsize=17,weight="bold",color="#19354c")
        fig.text(.055,.902,"黑线  实测值     彩线  在线预测     阴影  GP 的 95% 预测区间",color="#40546a",fontsize=11)
        fig.text(.985,.902,"各面板标注当前时段 RMSE（m/s²）",ha="right",color="#40546a")
        for col,(name,color) in enumerate(methods.items()):
            for row,axis in enumerate("xyz"):
                ax=axes[row,col]
                part=tables[name].loc[state,axis].loc[round(start*20):round(stop*20)]
                time=part.index.to_numpy()/20
                if "lower" in part:
                    ax.fill_between(time,part.lower.to_numpy(),part.upper.to_numpy(),color=color,alpha=.21)
                ax.plot(time,part.truth,color="#242c34",lw=1.55 if zoom else .75)
                ax.plot(time,part.online,color=color,lw=1.65 if zoom else .82,ls="--" if zoom else "-")
                if not zoom:
                    ax.axvspan(*window,color="#e5ad20",alpha=.22)
                ax.set_xlim(start,stop)
                ax.grid(alpha=.16)
                value=np.sqrt(np.mean((part.online-part.truth)**2))
                heading="NF-RLS (λ=0.95)" if name=="NF-RLS" else name
                ax.set_title(f"{heading}     {value:.4f}",color=color,weight="bold",fontsize=11)
                if not col:
                    ax.set_ylabel(axis.upper()+"  (m/s²)")
                if row==2:
                    ax.set_xlabel("时间 (s)")
        for ext in ("png","pdf"):
            fig.savefig(out/f"state{state}_{'zoom' if zoom else 'full'}.{ext}",dpi=155)
        plt.close(fig)

"""Score the expanded-region experiment and draw paired and learning-curve views."""
from expanded_gap_train import OUT, SEEDS
from expanded_region_curves import GROUPS, MIN_VISITS, WINDOW, WARMUP, get_model, inside
from expanded_region_replot import coverage
from data_coverage import np, pd, plt, torch, training
from scipy.stats import t


BINS = ((10,25),(25,50),(50,100),(100,150),(150,200),(200,250))
METRICS = {
    "RMSE": r"RMSE (deg/s$^2$)",
    "latent_var": "Mean latent variance",
    "within_var": "Mean within-task GP variance",
    "between_var": "Between-particle mean variance",
}
KERNEL = {
    "within_sd": r"Mean $\sqrt{\mathrm{E}_k[v_k]}$ (deg/s$^2$)",
    "kernel_diag_sd": r"Mean $\mathrm{SD}_k[v_k]$ ((deg/s$^2$)$^2$)",
}


@torch.inference_mode()
def predictions(path,data):
    model,(xc,xs,yc,ys,sd)=get_model(path,10)
    x=(torch.as_tensor(data["x"],dtype=torch.float32)-xc)/xs
    scale=float(ys)
    obs=(data["yn"][...,0].astype(float)-float(yc))/scale
    truth=data["y"][...,0]
    outputs=[model.outputs(xx) for xx in x.split(20)]
    mean,feat=(torch.cat(part,dim=1).double().numpy() for part in zip(*outputs))
    mean=mean[...,0]
    shape=feat.shape[:2]
    r=feat.shape[-1]
    cov=np.broadcast_to(np.eye(r),(*shape,r,r)).copy()
    weights=np.zeros((*shape,r))
    prior_diag=(feat**2).sum(-1)*scale**2
    prior=values(mean*scale+float(yc),prior_diag,truth)
    online={key:np.empty_like(truth,dtype=float) for key in prior}
    for i in range(x.shape[1]):
        f=feat[:,:,i]
        cf=(cov@f[...,None])[...,0]
        diag=np.maximum((f*cf).sum(-1),0)
        mu=mean[:,:,i]+(f*weights).sum(-1)
        for key,v in values(mu*scale+float(yc),diag*scale**2,truth[:,i]).items():
            online[key][:,i]=v
        gain=cf/(diag+float(sd)**2)[...,None]
        weights+=gain*(obs[:,i]-mu)[...,None]
        cov-=gain[..., :,None]*cf[...,None,:]
        cov=(cov+cov.swapaxes(-1,-2))/2
    for key in prior:
        np.testing.assert_allclose(prior[key][:,0],online[key][:,0],rtol=1e-7,atol=1e-9)
        assert np.isfinite(online[key]).all()
    return prior,online


def values(mean,diag,truth):
    within=diag.mean(0)
    between=mean.var(0)
    return dict(mse=(mean.mean(0)-truth)**2,within_var=within,between_var=between,
                latent_var=within+between,within_sd=np.sqrt(within),kernel_diag_sd=diag.std(0))


def reduce(values,keep,sl):
    out={k:v[keep,sl].mean() for k,v in values.items()}
    out["RMSE"]=np.sqrt(out.pop("mse"))
    return out


def mark(ax,data,key):
    for c,condition in enumerate(("normal","gap")):
        sub=data[data.condition==condition]
        for i,name in enumerate(GROUPS):
            vals=sub[sub.group==name].sort_values("seed")[key].to_numpy()
            pos=i+(c-.5)*.32
            ax.scatter(pos+np.linspace(-.06,.06,len(vals)),vals,color=f"C{c}",s=16,alpha=.65)
            ax.plot(pos,vals.mean(),marker="_",ms=17,mew=2.5,color=f"C{c}",label=condition if i==0 else None)
    ax.set(xticks=[0,1],xticklabels=GROUPS)
    ax.grid(axis="y",alpha=.2)
    ax.ticklabel_format(axis="y",style="sci",scilimits=(-3,3))


def comparison(frame):
    for phase,section in frame.groupby("phase"):
        fig,axes=plt.subplots(1,4,figsize=(14,4),layout="constrained")
        for ax,(key,label) in zip(axes,METRICS.items()):
            mark(ax,section,key)
            ax.set_ylabel(label if key=="RMSE" else label+"\n"+r"[(deg/s$^2$)$^2$]")
        axes[0].legend()
        title="Before identification (zero observations)" if phase=="prior" else "Online (predict before update)"
        fig.suptitle(f"{title} | PACOH-GP K=10, 100 training trajectories")
        fig.savefig(OUT/f"{phase}.png",dpi=200)
        plt.close(fig)


def ribbon(ax,points,key,label,color,style):
    grouped=points.groupby("past_first")[key].agg(["mean","std","count"])
    x=grouped.index.to_numpy()
    low=grouped["mean"]-t.ppf(.975,grouped["count"]-1)*grouped["std"]/np.sqrt(grouped["count"])
    high=2*grouped["mean"]-low
    ax.plot(x,grouped["mean"],"o",lw=1.6,linestyle=style,color=color,label=label)
    ax.fill_between(x,low,high,color=color,alpha=.12)


def curves(frame):
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),sharey=True,layout="constrained")
    for ax,group in zip(axes,GROUPS):
        for condition,color in (("normal","tab:blue"),("gap","tab:orange")):
            for split,style in (("Meta-train","--"),("Meta-test","-")):
                series=frame[(frame.group==group)&(frame.condition==condition)&(frame.split==split)]
                ribbon(ax,series,"RMSE",f"{condition} ({split})",color,style)
        ax.set(title=group,xlabel="Past observations at start of scoring window",
               xscale="log",xticks=[a for a,_ in BINS],xticklabels=[a for a,_ in BINS])
        ax.grid(alpha=.2)
    axes[0].set_ylabel(r"Online RMSE (deg/s$^2$)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=2,frameon=False)
    fig.savefig(OUT/"rmse_pacoh_by_coverage_and_cohort.png",dpi=200)
    plt.close(fig)

    for group in GROUPS:
        assert len(frame[(frame.group==group)&(frame.split=="Meta-test")])==len(SEEDS)*2*len(BINS)
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
    for ax,(key,label) in zip(axes,KERNEL.items()):
        for condition,color in (("normal","tab:blue"),("gap","tab:orange")):
            for group,style in zip(GROUPS,("-","--")):
                series=frame[(frame.group==group)&(frame.condition==condition)&(frame.split=="Meta-test")]
                ribbon(ax,series,key,f"{condition} | {group}",color,style)
        ax.set(xlabel="Past observations at start of scoring window",ylabel=label,
               xscale="log",xticks=[a for a,_ in BINS],xticklabels=[a for a,_ in BINS])
        ax.grid(alpha=.2)
        ax.ticklabel_format(axis="y",style="sci",scilimits=(-3,3))
    axes[0].set_title("Within-task posterior standard deviation")
    axes[1].set_title("Disagreement in posterior kernel diagonals")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=2,frameon=False)
    fig.savefig(OUT/"online_kernel_sd.png",dpi=200)
    plt.close(fig)


def paired(frame):
    keys=[*METRICS,*KERNEL]
    pivot=frame.pivot(index=["phase","group","seed"],columns="condition",values=keys)
    effect=pivot.xs("gap",axis=1,level=1)-pivot.xs("normal",axis=1,level=1)
    interaction=(effect.xs(GROUPS[0],level="group")-effect.xs(GROUPS[1],level="group")).assign(
        group="High minus low").set_index("group",append=True).reorder_levels(["phase","group","seed"])
    rows=[]
    for (phase,group),block in pd.concat([effect,interaction]).groupby(level=["phase","group"]):
        for key,series in block.items():
            avg=series.mean()
            half=t.ppf(.975,len(series)-1)*series.std()/np.sqrt(len(series))
            rows.append(dict(phase=phase,group=group,metric=key,gap_minus_normal=avg,
                             low=avg-half,high=avg+half,pairs=len(series)))
    pd.DataFrame(rows).to_csv(OUT/"paired_effects.csv",index=False)


def main():
    keys=("x","yn","y")
    with training.DATASET.open("rb") as f:
        test=training.load_legacy(f,"full_bayesian")["test"]
    test={k:test[k][:,:WINDOW] for k in keys}
    with np.load(OUT/"paired_datasets.npz") as f:
        train={g:{k:f[f"{g}_{k}"][:,:WINDOW] for k in keys} for g in ("normal","gap")}
    coverage(OUT,test,OUT)
    results,windows=[],[]
    for seed in SEEDS:
        for condition in train:
            path=OUT/f"{condition}_{seed}.pt"
            for split,data in (("Meta-train",train[condition]),("Meta-test",test)):
                prior,online=predictions(path,data)
                visits=inside(data["x"]).sum(1)>=MIN_VISITS
                for group,keep in zip(GROUPS,(visits,~visits)):
                    if not keep.any():
                        continue
                    label=dict(seed=seed,condition=condition,split=split,group=group,trajectories=int(keep.sum()))
                    if split=="Meta-test":
                        for phase,v in (("prior",prior),("online",online)):
                            results.append(dict(**label,phase=phase,**reduce(v,keep,slice(WARMUP,None))))
                    for a,b in BINS:
                        windows.append(dict(**label,past_first=a,past_stop=b,**reduce(online,keep,slice(a,b))))
    frame=pd.DataFrame(results)
    timeline=pd.DataFrame(windows)
    assert len(frame)==40
    assert frame.trajectories.isin([16,34]).all()
    frame.to_csv(OUT/"metrics_by_seed.csv",index=False)
    timeline.to_csv(OUT/"by_observation_window.csv",index=False)
    frame.groupby(["phase","group","condition"])[[*METRICS,*KERNEL]].mean().to_csv(OUT/"summary.csv")
    comparison(frame)
    curves(timeline)
    paired(frame)
    print(frame.groupby(["phase","group","condition"])[[*METRICS,*KERNEL]].mean().to_string())


if __name__=="__main__":
    main()


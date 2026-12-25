"""Replot prior, causal online and training coverage under the expanded region."""
from matplotlib.colors import LogNorm

from expanded_region_curves import GROUPS, MIN_VISITS, WINDOW, WARMUP, inside
from data_coverage import evaluate, np, pd, plt, torch, training
from trajectory_coverage_regional import COUNTS, METRICS, load_checkpoint, predict


def rows_for(path, test, online, labels):
    x = torch.as_tensor(test["x"], dtype=torch.float32)
    truth = test["y"][..., 0]
    prior = predict(path, x)["prior"]
    cohorts = inside(test["x"]).sum(1) >= MIN_VISITS
    for phase, values in (("prior", prior), ("online", online)):
        for group, mask in zip(GROUPS, (cohorts, ~cohorts)):
            section = (mask, slice(WARMUP, None))
            yield dict(**labels, phase=phase, group=group, trajectories=int(mask.sum()),
                       points=int(mask.sum())*(WINDOW-WARMUP),
                       RMSE=np.sqrt(np.mean((values["mean"][section]-truth[section])**2)),
                       **{key: values[key][section].mean() for key in METRICS if key!="RMSE"})


def plot(frame, out, sweep):
    for phase, rows in frame.groupby("phase"):
        fig, axes = plt.subplots(1, 3, figsize=(12,4), layout="constrained")
        for ax,(key,label) in zip(axes,METRICS.items()):
            if sweep:
                for group,g in rows.groupby("group",sort=False):
                    ax.plot(g.N,g[key],"o-",label=group)
                ax.set(xscale="log",xticks=COUNTS,xticklabels=COUNTS,xlabel="Training trajectories")
            else:
                for j,condition in enumerate(("normal","gap")):
                    means=rows[rows.condition==condition].groupby("group")[key].mean()
                    for i,group in enumerate(GROUPS):
                        pos=i+(j-.5)*.34
                        values=rows[(rows.condition==condition)&(rows.group==group)].sort_values("seed")[key]
                        color=f"C{j}"
                        ax.scatter(pos+np.linspace(-.06,.06,len(values)),values,color=color,s=14,alpha=.6)
                        ax.plot(pos,means[group],marker="_",ms=16,mew=2.5,color=color,
                                label=condition if i==0 else None)
                ax.set(xticks=[0,1],xticklabels=GROUPS)
            ax.set_ylabel(label)
            ax.grid(axis="y",alpha=.2)
            ax.ticklabel_format(axis="y",style="sci",scilimits=(-3,3))
        axes[0].legend()
        text="Zero-observation prior" if phase=="prior" else "Online: predict then update"
        fig.suptitle(f"PACOH-GP (K=10), {text} | Expanded R, scoring points 11–250")
        fig.savefig(out/f"{phase}.png",dpi=200)
        plt.close(fig)


def coverage(gap_source,test,out):
    edges=[np.linspace(lo,hi,101) for lo,hi in ((-4,4),(-10,10))]
    with np.load(gap_source/"paired_datasets.npz") as f:
        groups={g:f[f"{g}_x"] for g in ("normal","gap")}
    hist={g:np.histogram2d(*x.reshape(-1,2).T,bins=edges)[0].T for g,x in groups.items()}
    norm=LogNorm(vmin=1,vmax=max(h.max() for h in hist.values()))
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),sharex=True,sharey=True,layout="constrained")
    high=inside(test["x"]).sum(1)>=MIN_VISITS
    for ax,(group,x) in zip(axes,groups.items()):
        im=ax.pcolormesh(*edges,np.ma.masked_equal(hist[group],0),norm=norm)
        for mask,color,label in ((~high,"tab:blue",GROUPS[1]),(high,"orangered",GROUPS[0])):
            ax.plot(test["x"][mask,:,0].T,test["x"][mask,:,1].T,color=color,lw=.5,alpha=.25)
            ax.plot([],[],color=color,label=label)
        ax.plot([.4,.4,4],[10,-.5,-.5],"k--",lw=1,label="Expanded R boundary")
        ax.set(title=f"{group}: {inside(x).sum():,} training points in R",
               xlabel=r"$\theta$ (deg)",xlim=(-4,4),ylim=(-10,10))
    axes[0].set_ylabel("p (deg/s)")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=3,frameon=False)
    fig.colorbar(im,ax=axes,label="Training points per bin")
    fig.savefig(out/"training_coverage.png",dpi=200)
    plt.close(fig)


def main():
    source=training.OUT.parent/"trajectory_coverage_k10"
    base=source/"expanded_region"
    sweep_out=base/"trajectory_count"
    gap_out=base/"equal_gap"
    for out in (sweep_out,gap_out):
        out.mkdir(exist_ok=True,parents=True)
    with training.DATASET.open("rb") as f:
        data=training.load_legacy(f,"full_bayesian")["test"]
    test={k:data[k][:,:WINDOW] for k in ("x","yn","y")}
    rows=[]
    for n in COUNTS:
        with np.load(source/f"n{n}_k10.npz") as f:
            online={k:f[k] for k in ("mean","within_gp_var","between_prior_var")}
        rows.extend(rows_for(source/f"n{n}_k10.pt",test,online,{"N":n}))
    frame=pd.DataFrame(rows)
    frame.to_csv(sweep_out/"metrics.csv",index=False)
    plot(frame,sweep_out,True)
    gap_source=source.parent/"equal_coverage_gap_k10"
    rows=[]
    for path in sorted(gap_source.glob("*.pt")):
        condition,seed=path.stem.split("_")
        model,_=load_checkpoint(path)
        stats=torch.load(path,map_location="cpu",weights_only=True)["normalization"]
        _,(mean,between,within)=evaluate(model,stats,test,10)
        online=dict(mean=mean,within_gp_var=within,between_prior_var=between)
        rows.extend(rows_for(path,test,online,{"condition":condition,"seed":int(seed)}))
    frame=pd.DataFrame(rows)
    frame.to_csv(gap_out/"metrics.csv",index=False)
    plot(frame,gap_out,False)
    coverage(gap_source,test,gap_out)
    assert len(frame)==40
    print(frame.groupby(["phase","group","condition"])[list(METRICS)].mean().to_string())


if __name__=="__main__":
    main()

"""Learning curves by trajectory exposure and causal predictive kernel spread."""
import json

from data_coverage import np, pd, plt, torch, training
from trajectory_coverage_regional import COUNTS, load_checkpoint


WINDOW = 250
WARMUP = 10
MIN_VISITS = 10
GROUPS = ("R-visiting", "Low R exposure")


def inside(x):
    return (x[..., 0] >= .4) & (x[..., 1] >= -.5)


def get_model(path, particles):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if particles:
        model, _ = load_checkpoint(path)
    else:
        cfg = training.build_config()
        cfg.dx, cfg.dy, cfg.dz, cfg.device, cfg.dropout, cfg.flag_normalize = 2, 1, saved.get("feature_rank", 4), "cpu", 0, False
        cfg.prior_mlp_width = saved.get("prior_mlp_width")
        model = training.LowRankPrior(cfg)
    if not particles:
        model.load_state_dict(saved["model"])
    return model.eval(), saved["normalization"]


@torch.inference_mode()
def scores(path, data, particles):
    model, (xc, xs, yc, ys, sd) = get_model(path, particles)
    scale, center, noise = float(ys), float(yc), float(sd)
    for start in range(0, len(data["x"]), 32):
        batch = {key: value[start:start+32] for key, value in data.items()}
        x = (torch.as_tensor(batch["x"], dtype=torch.float32)-xc)/xs
        obs = (batch["yn"][..., 0].astype(float)-center)/scale
        if particles:
            offsets, features = model.outputs(x)
        else:
            offsets, features = (a.unsqueeze(0) for a in model(x))
        offsets, features = offsets[..., 0].numpy().astype(float), features.numpy().astype(float)
        rank = features.shape[-1]
        cov = np.broadcast_to(np.eye(rank), (*features.shape[:2], rank, rank)).copy()
        weights = np.zeros(features.shape[:2]+(rank,))
        shape = obs.shape
        error, within, spread = (np.empty(shape) for _ in range(3))
        for i in range(shape[1]):
            f = features[:, :, i]
            cf = (cov @ f[..., None])[..., 0]
            diag = np.maximum((f*cf).sum(-1), 0)
            mu = offsets[:, :, i]+(f*weights).sum(-1)
            error[:, i] = (mu.mean(0)*scale+center-batch["y"][:, i, 0])**2
            within[:, i] = np.sqrt(diag.mean(0))*scale
            spread[:, i] = diag.std(0)*scale**2
            gain = cf/(diag+noise**2)[..., None]
            weights += gain*(obs[:, i]-mu)[..., None]
            cov -= gain[..., :, None]*cf[..., None, :]
            cov = (cov+cov.swapaxes(-1,-2))/2
        assert np.isfinite(error).all() and np.isfinite(within).all() and np.isfinite(spread).all()
        for j, visits in enumerate(inside(batch["x"]).sum(1)):
            sl = slice(WARMUP,None)
            yield dict(trajectory=start+j, visits=int(visits),
                       group=GROUPS[0] if visits>=MIN_VISITS else GROUPS[1],
                       mse=error[j,sl].mean(), within_sd=within[j,sl].mean(),
                       kernel_diag_spread=spread[j,sl].mean())


def summaries(frame, group_cols):
    rng = np.random.default_rng(101)
    rows = []
    for labels, group in frame.groupby(group_cols):
        row = dict(zip(group_cols,labels), trajectories=len(group))
        for key,name in (("mse","RMSE"),("within_sd","within_sd"),("kernel_diag_spread","kernel_diag_spread")):
            values = group[key].to_numpy()
            transform = np.sqrt if key=="mse" else lambda x:x
            row[name] = float(transform(values.mean()))
            if len(values)>1:
                resamples = rng.choice(values,size=(2000,len(values)),replace=True)
                low,high = np.quantile(transform(resamples.mean(1)),[.025,.975])
                row.update({name+"_low":low,name+"_high":high})
        rows.append(row)
    return pd.DataFrame(rows)


def display_line(ax, rows, key, label, color, linestyle):
    rows = rows.sort_values("N")
    ax.plot(rows.N,rows[key],"o",linestyle=linestyle,color=color,label=label)
    if key+"_low" in rows:
        ax.fill_between(rows.N,rows[key+"_low"],rows[key+"_high"],color=color,alpha=.13)


def plots(summary, out):
    fig,axes = plt.subplots(1,2,figsize=(10,4.3),sharey=True,layout="constrained")
    for ax,cohort in zip(axes,GROUPS):
        subset = summary[summary.group==cohort]
        for (method,split),g in subset.groupby(["method","split"]):
            if method=="PACOH-GP":
                color = "tab:red" if split=="Meta-test" else "tab:green"
            else:
                color = "tab:orange" if split=="Meta-test" else "tab:blue"
            display_line(ax,g,"RMSE",f"{method} ({split})",color,"-" if method=="PACOH-GP" else "--")
        ax.set(title=cohort,xlabel="Training trajectories",xscale="log",xticks=COUNTS,xticklabels=COUNTS)
        ax.grid(alpha=.2)
    axes[0].set_ylabel(r"Online RMSE (deg/s$^2$)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=2,frameon=False)
    fig.savefig(out/"rmse_learning_curves.png",dpi=200)
    plt.close(fig)

    fig,axes = plt.subplots(1,2,figsize=(10,4.3),layout="constrained")
    subset=summary[(summary.split=="Meta-test")&(summary.method=="PACOH-GP")]
    for ax,key,label in zip(axes,("within_sd","kernel_diag_spread"),
                            (r"Mean $\sqrt{\mathbb{E}_k[v_k]}$ (deg/s$^2$)",
                             r"Mean $\mathrm{SD}_k[v_k]$ ((deg/s$^2$)$^2$)")):
        for group,color in zip(GROUPS,("tab:red","tab:blue")):
            display_line(ax,subset[subset.group==group],key,group,color,"-")
        ax.set(xlabel="Training trajectories",ylabel=label,xscale="log",xticks=COUNTS,xticklabels=COUNTS)
        ax.grid(alpha=.2)
        ax.ticklabel_format(axis="y",style="sci",scilimits=(-3,3))
    axes[0].set_title("Within-task GP posterior scale")
    axes[1].set_title("Disagreement in posterior kernel diagonals")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=2,frameon=False)
    fig.savefig(out/"online_kernel_sd.png",dpi=200)
    plt.close(fig)


def main():
    source = training.OUT.parent/"trajectory_coverage_k10"
    out = source/"expanded_region"
    out.mkdir(exist_ok=True)
    cols = ("x","y","yn")
    with training.DATASET.open("rb") as f:
        original = training.load_legacy(f,"full_bayesian")["test"]
    test = {k:original[k][:,:WINDOW] for k in cols}
    with np.load(source/"generated_training_trajectories.npz") as saved:
        train = {k:saved[k][:,:WINDOW] for k in cols}
    rows = []
    for n in COUNTS:
        for particles,method in ((0,"Prior GP"),(10,"PACOH-GP")):
            for split, data in (("Meta-train",{k:v[:n] for k,v in train.items()}),("Meta-test",test)):
                rows.extend(dict(N=n,method=method,split=split,**row)
                            for row in scores(source/f"n{n}_k{particles}.pt",data,particles))
        print("Completed",n,flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out/"per_trajectory.csv",index=False)
    summary=summaries(frame,["N","method","split","group"])
    summary.to_csv(out/"learning_curve_summary.csv",index=False)
    plots(summary,out)

    gap_source=source.parent/"equal_coverage_gap_k10"
    rows=[]
    for path in sorted(gap_source.glob("*.pt")):
        group,seed=path.stem.split("_")
        rows.extend(dict(condition=group,seed=int(seed),**row) for row in scores(path,test,10))
    gap=pd.DataFrame(rows)
    gap.to_csv(out/"gap_per_trajectory.csv",index=False)
    by_seed=gap.groupby(["condition","seed","group"])[["mse","within_sd","kernel_diag_spread"]].mean()
    by_seed["RMSE"]=np.sqrt(by_seed.pop("mse"))
    by_seed.to_csv(out/"gap_by_seed.csv")
    with np.load(gap_source/"paired_datasets.npz") as data:
        gap_coverage={k:int(inside(data[f"{k}_x"]).sum()) for k in ("normal","gap")}
    meta=dict(region="theta >= 0.4 deg and p >= -0.5 deg/s", window=WINDOW,
              warmup_points=WARMUP,min_visits=MIN_VISITS,gap_training_points_inside=gap_coverage,
              test_R_points=int(inside(test["x"]).sum()),
              test_R_visiting=int((inside(test["x"]).sum(1)>=MIN_VISITS).sum()),
              bands="95% trajectory bootstrap conditional on the fitted checkpoint; absent for n=1")
    (out/"protocol.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(summary[summary.split=="Meta-test"].to_string(index=False))
    print(by_seed.groupby(["condition","group"]).mean().to_string())


if __name__=="__main__":
    main()

"""Sweep training-task counts for the Wingrock left-half-plane coverage experiment."""
import json

from halfplane_gap_train import generate, simulate, gaussian_filter1d, maximum_filter1d, fit, STEPS, BATCH
import halfplane_gap_train as generator
from expanded_gap_online_ce import predict
from data_coverage import np, pd, plt, torch, training


COUNTS = (5, 10, 20, 50, 100, 200)
SEED = 101
OUT = training.OUT.parent / "left_halfplane_task_count"


def dataset(cfg):
    path = OUT / "training.npz"
    if not path.exists():
        generator.COUNT = COUNTS[-1]
        candidate = generate(cfg)
        # Anticipate excursions out of R and lower the original reference smoothly.
        envelope = gaussian_filter1d(maximum_filter1d((candidate["x"][...,0]>=-.20).astype(float),
                                                     size=51,axis=1),sigma=9,axis=1)
        envelope = np.pad(envelope[:,18:],((0,0),(0,18)),mode="edge")
        ref = np.clip(candidate["theta_d"]-.85*envelope,-cfg.train_amp,cfg.train_amp)
        x,y = map(np.stack,zip(*(simulate(r,a,cfg) for r,a in zip(ref,candidate["a"]))))
        yn = y + (candidate["yn"]-candidate["y"])
        np.savez_compressed(path,x=x,y=y,yn=yn,a=candidate["a"],theta_d=ref)
    with np.load(path) as f:
        result = {k:f[k] for k in ("x","yn","y")}
    assert result["x"].shape==(200,750,2)
    return result


def plot(frame, output=OUT, *, ylabel="Online RMSE"):
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    colors = {"Prior GP": "tab:blue", "PACOH-GP": "tab:orange", "PACOH-GP + EM": "tab:green",
              "PACOH-GP (P+I, no hyperprior)": "tab:orange",
              "PACOH-GP (P+I, hyperprior)": "tab:green",
              "PACOH-GP (P+0.5I at init)": "tab:purple"}
    for method, group in frame.groupby("method", sort=False):
        color = colors[method]
        for region, style, marker in (("Inside R", "-", "o"), ("Outside R", "--", "s")):
            rows = group[group.region == region].sort_values("N")
            ax.plot(rows.N, rows.RMSE, color=color, linestyle=style, marker=marker,
                    label=f"{method} | {region}")
            ax.fill_between(rows.N, rows.low, rows.high, color=color, alpha=.10)
    ax.set(xlabel="Training trajectories", ylabel=ylabel + r" (deg/s$^2$)",
           xscale="log", xticks=COUNTS, xticklabels=COUNTS)
    ax.grid(alpha=.2)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(output / "rmse_learning_curves.png", dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    cfg=training.build_config()
    data=dataset(cfg)
    with training.DATASET.open("rb") as f:
        saved=training.load_legacy(f,"full_bayesian")["test"]
    test={k:saved[k][:,:250] for k in ("x","y","yn")}
    left=test["x"][:,10:,0]<0
    # Use identical bootstrap trajectory draws for every method and count.
    boot=np.random.default_rng(SEED).integers(0,len(left),size=(2000,len(left)))
    occupancy={n:int((data["x"][:n,:,0]>=0).sum()) for n in COUNTS}
    (OUT/"protocol.json").write_text(json.dumps(dict(R="theta < 0",counts=COUNTS,steps=STEPS,
         K=10,model_seed=SEED,dataset_seed=generator.DATA_SEED,points_per_train_trajectory=750,
         points_outside_R_by_count=occupancy,normalization="within each gap training subset; shared by methods",
         max_batch=BATCH,test_trajectories=len(left),first_scored_index=10,plotted_intervals="paired test-trajectory bootstrap"),
         indent=2),encoding="utf-8")
    print("Outside R points by count:",occupancy,flush=True)
    rows=[]
    for n in COUNTS:
        rng=np.random.default_rng(SEED)
        ids=torch.as_tensor(np.stack([rng.choice(n,min(BATCH,n),replace=False) for _ in range(STEPS)]),
                            device=training.device)
        for particles,method in ((0,"Prior GP"),(10,"PACOH-GP")):
            path=OUT/f"n{n}_k{particles}.pt"
            if not path.exists():
                model,stats=fit(data,n,particles,ids,float(cfg.stdM.item()),seed=SEED)
                tmp=path.with_suffix(".tmp")
                torch.save(dict(model=model.state_dict(),normalization=stats),tmp)
                tmp.replace(path)
            _,means,truth=predict(path,test,particles)
            error=(means.mean(0)[:,10:]-truth[:,10:])**2
            for region,mask in (("Inside R",left),("Outside R",~left)):
                total=np.where(mask,error,0).sum(1)
                points=mask.sum(1)
                samples=np.sqrt(total[boot].sum(1)/points[boot].sum(1))
                low,high=np.quantile(samples,[.025,.975])
                rows.append(dict(N=n,method=method,region=region,points=int(points.sum()),
                                 RMSE=np.sqrt(total.sum()/points.sum()),low=low,high=high))
            print(rows[-2:],flush=True)
            pd.DataFrame(rows).to_csv(OUT/"rmse_by_region.csv",index=False)
    frame=pd.DataFrame(rows)
    assert len(frame)==24 and np.isfinite(frame.RMSE).all()
    plot(frame)
    print(frame.pivot(index=["N","region"],columns="method",values="RMSE").to_string())


if __name__=="__main__":
    main()

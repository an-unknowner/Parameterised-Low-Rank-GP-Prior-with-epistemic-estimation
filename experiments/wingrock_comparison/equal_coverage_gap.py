"""Matched Wingrock coverage intervention at fixed trajectory count."""
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.special import rel_entr
from scipy.stats import t

from trajectory_coverage import BATCH, SEED, STEPS, fit
from trajectory_coverage_regional import METRICS, PHASES, load_checkpoint, predict, region
from data_coverage import evaluate, np, pd, plt, torch, training
from models.wingrock.wing_rock import WingRock


COUNT = 100
SEEDS = (101, 102, 103, 104, 105)


def simulate(reference, a, cfg):
    system = WingRock(delta_t=cfg.dt, tau=cfg.tau)
    system.set_W(a)
    x = np.empty((len(reference), 2), dtype=np.float32)
    y = np.empty((len(reference), 1), dtype=np.float32)
    for i, target in enumerate(reference):
        theta, rate, _, delta, _, _ = system.update(system.controller_update(float(target)))
        x[i], y[i, 0] = (theta, rate), delta
    return x, y


def outside_histogram(x):
    points = x[~region(x)]
    hist, *_ = np.histogram2d(*points.T, bins=(np.linspace(-4, 4, 25), np.linspace(-10, 10, 25)))
    return hist / hist.sum()


def design(base, cfg, out):
    x = base["x"]
    baseline = int(region(x).sum())
    # Anticipate excursions using the nominal rollout, accounting for reference filtering.
    positive_lobe = (x[..., 0] >= .34) & (x[..., 1] >= -.75)
    envelope = gaussian_filter1d(maximum_filter1d(positive_lobe.astype(float), size=45, axis=1),
                                 sigma=9, axis=1)
    envelope = np.pad(envelope[:, 18:], ((0, 0), (0, 18)), mode="edge")
    baseline_hist = outside_histogram(x)
    candidates = []
    for amplitude in (.30, .55, .80, 1.10):
        ref = np.clip(base["theta_d"] - amplitude * envelope, -cfg.train_amp, cfg.train_amp)
        x_new, y_new = map(np.stack, zip(*(simulate(r, a, cfg) for r, a in zip(ref, base["a"]))))
        histogram = outside_histogram(x_new)
        midpoint = (histogram + baseline_hist) / 2
        divergence = .5 * np.sum(rel_entr(histogram, midpoint) + rel_entr(baseline_hist, midpoint))
        inside = int(region(x_new).sum())
        print("Reference shift", amplitude, "R points", inside, "outside JS", divergence, flush=True)
        candidates.append((amplitude, inside, divergence, x_new, y_new, ref))
    feasible = [row for row in candidates if row[1] <= .20 * baseline]
    if not feasible:
        raise RuntimeError("Reference candidates did not reach the preset coverage reduction")
    amplitude, inside, divergence, x_new, y_new, ref = min(feasible, key=lambda r: r[2])
    gap = dict(x=x_new, y=y_new, yn=y_new+(base["yn"]-base["y"]), a=base["a"], theta_d=ref)
    np.savez_compressed(out / "paired_datasets.npz",
                        **{f"{group}_{key}": value for group, data in (("normal", base), ("gap", gap))
                           for key, value in data.items()})
    pd.DataFrame([dict(shift=a, inside_points=i, outside_js=j, selected=a==amplitude)
                  for a,i,j,*_ in candidates]).to_csv(out / "reference_design.csv", index=False)
    print("Selected", amplitude, "normal", baseline, "gap", inside, flush=True)
    return gap


def plot_coverage(data, test_x, out):
    from matplotlib.patches import Rectangle
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True, layout="constrained")
    theta, rate = (np.linspace(lo, hi, 101) for lo, hi in ((-4, 4), (-10, 10)))
    histograms = {name: np.histogram2d(*group["x"].reshape(-1, 2).T,
                                       bins=(theta, rate))[0].T for name, group in data.items()}
    vmax = max(counts.max() for counts in histograms.values())
    for ax, (name, group) in zip(axes, data.items()):
        im = ax.pcolormesh(theta, rate, np.ma.masked_equal(histograms[name], 0),
                           vmin=0, vmax=vmax)
        ax.plot(test_x[..., 0].T, test_x[..., 1].T, color="orangered", alpha=.12, lw=.5)
        ax.add_patch(Rectangle((.5, 0), .5, 10, fill=False, edgecolor="black", linestyle="--"))
        ax.set(title=f"{name}: {region(group['x']).sum():,} points in R",
               xlabel=r"$\theta$ (deg)", xlim=(-4,4), ylim=(-10,10))
    axes[0].set_ylabel("p (deg/s)")
    fig.colorbar(im, ax=axes, label="Training points per bin")
    fig.savefig(out / "training_coverage.png", dpi=200)
    plt.close(fig)


def report(rows, out):
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "per_seed.csv", index=False)
    keys = list(METRICS)
    frame.groupby(["phase","group","region"])[keys].agg(["mean","std"]).to_csv(out/"summary.csv")
    paired = frame.pivot(index=["seed","phase","region"],columns="group",values=keys)
    delta = paired.xs("gap",axis=1,level=1)-paired.xs("normal",axis=1,level=1)
    effect = pd.concat([delta, (delta.xs("Inside R",level="region")-
                               delta.xs("Outside R",level="region")).assign(region="Inside minus outside")
                       .set_index("region",append=True)])
    stats = effect.groupby(["phase","region"]).agg(["mean","std","count"])
    result = []
    for (phase, area), values in stats.iterrows():
        for key in keys:
            m,s,n = values[key][["mean","std","count"]]
            half = t.ppf(.975,n-1)*s/np.sqrt(n) if n>1 else np.nan
            result.append(dict(phase=phase,region=area,metric=key,delta=m,low=m-half,high=m+half,pairs=int(n)))
    pd.DataFrame(result).to_csv(out/"paired_effects.csv",index=False)
    for phase, title in PHASES.items():
        fig, axes = plt.subplots(1,3,figsize=(11,3.8),layout="constrained")
        means = frame[frame.phase==phase].groupby(["group","region"])[keys].mean()
        for ax,(key,label) in zip(axes,METRICS.items()):
            for j,group in enumerate(("normal","gap")):
                values = means.loc[group,key].reindex(["Inside R","Outside R"])
                ax.bar(np.arange(2)+(j-.5)*.35,values,width=.35,label=group)
                for i,area in enumerate(values.index):
                    individual = frame[(frame.phase==phase)&(frame.group==group)&(frame.region==area)][key]
                    ax.scatter(np.full(len(individual),i+(j-.5)*.35),individual,s=9,color="black")
            ax.set(xticks=[0,1],xticklabels=["Inside R","Outside R"],ylabel=label)
            ax.ticklabel_format(axis="y",style="sci",scilimits=(-3,3))
        axes[0].legend()
        fig.suptitle(f"{title} | 100 trajectories, PACOH-GP K=10")
        fig.savefig(out/f"{phase}.png",dpi=200)
        plt.close(fig)


def main():
    out = training.OUT.parent / "equal_coverage_gap_k10"
    out.mkdir(exist_ok=True)
    source = out.parent/"trajectory_coverage_k10"/"generated_training_trajectories.npz"
    with np.load(source) as saved:
        base = {k:saved[k][:COUNT] for k in ("x","y","yn","a","theta_d")}
    with training.DATASET.open("rb") as stream:
        test = training.load_legacy(stream,"full_bayesian")["test"]
    cfg = training.build_config()
    if (out/"paired_datasets.npz").exists():
        with np.load(out/"paired_datasets.npz") as saved:
            gap = {k:saved[f"gap_{k}"] for k in base}
    else:
        gap = design(base,cfg,out)
    assert base["x"].shape==gap["x"].shape==(100,750,2)
    assert np.array_equal(base["a"],gap["a"])
    np.testing.assert_allclose(base["yn"]-base["y"],gap["yn"]-gap["y"],atol=2e-6)
    data = {"normal":base,"gap":gap}
    plot_coverage(data,test["x"],out)
    mask = region(test["x"])
    truth = test["y"][...,0]
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        batches = torch.as_tensor(np.stack([rng.choice(COUNT,BATCH,replace=False) for _ in range(STEPS)]),
                                  device=training.device)
        for group, train in data.items():
            path = out/f"{group}_{seed}.pt"
            if not path.exists():
                print("TRAIN",group,seed,flush=True)
                model,stats = fit(train,COUNT,10,batches,float(cfg.stdM.item()),
                                  normalization_data=base, seed=seed)
                torch.save(dict(model=model.state_dict(),normalization=stats),path)
            else:
                model_cpu, _ = load_checkpoint(path)
                saved = torch.load(path,map_location="cpu",weights_only=True)
                model,stats = model_cpu,saved["normalization"]
            _,(mean,between,within) = evaluate(model,stats,test,10)
            predictions = predict(path, torch.as_tensor(test["x"], dtype=torch.float32))
            predictions["online"] = dict(mean=mean,within_gp_var=within,between_prior_var=between)
            for phase, values in predictions.items():
                for area, select in (("Inside R",mask),("Outside R",~mask)):
                    rows.append(dict(seed=seed,group=group,phase=phase,region=area,points=int(select.sum()),
                                     RMSE=np.sqrt(np.mean((values["mean"][select]-truth[select])**2)),
                                     **{key:values[key][select].mean() for key in METRICS if key!="RMSE"}))
        report(rows,out)
    assert len(rows) == len(SEEDS) * len(data) * len(PHASES) * 2


if __name__ == "__main__":
    main()


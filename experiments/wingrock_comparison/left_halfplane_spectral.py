"""D-group spectral projection for the Wingrock grid sweep."""
from left_halfplane_task_count import BATCH, SEED, dataset, fit, training, torch
from left_halfplane_online_grid import OUTPUT, OUT, COUNTS, np

BASELINE = OUTPUT / "spectral_4_2"
WIDTH = 32
RESULT = OUTPUT / f"spectral_4_2_width{WIDTH}"
STEPS = 3000


def train(feature_rank=4):
    torch.set_num_threads(1)
    checkpoints = RESULT / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    cfg = training.build_config()
    data = dataset(cfg)
    for n in COUNTS:
        rng = np.random.default_rng(SEED)
        batches = torch.as_tensor(
            np.stack([rng.choice(n, min(BATCH, n), replace=False) for _ in range(STEPS)]),
            device=training.device)
        for k in (0, 10):
            path = checkpoints / f"n{n}_k{k}.pt"
            if path.exists():
                continue
            model, stats = fit(data, n, k, batches, float(cfg.stdM.item()), seed=SEED,
                               progress_steps=STEPS, pacoh_covariance_shift=0.,
                               pacoh_initial_covariance_shift=.5 if k else 0.,
                               pacoh_use_hyperprior=False, spectral_limits=(4., 2.),
                               prior_mlp_width=WIDTH, feature_rank=feature_rank)
            tmp = path.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), normalization=stats,
                            steps=STEPS, feature_rank=feature_rank, prior_mlp_width=WIDTH, mean_limit=4., feature_limit=2.), tmp)
            tmp.replace(path)



def evaluate():
    from scipy.special import ndtr
    from evaluation import Q
    from expanded_region_curves import get_model
    from left_halfplane_online_grid import DEST, REGIONS, MODELS, terminal_prediction, pd, plt, plot

    with np.load(DEST / "experiment.npz") as data:
        x, yn = data["x"], data["yn"]
    with np.load(OUTPUT / "grid.npz") as data:
        grid, truth = data["grid"], data["truth"]
    norms, rows = [], []
    for n in COUNTS:
        for name, k, _ in MODELS:
            path = RESULT / "checkpoints" / f"n{n}_k{k}.pt"
            model, _ = get_model(path, k)
            template = model.template if k else model
            for network in (template.mean, template.ker.phi):
                sizes = [layer.out_features for layer in network if isinstance(layer, torch.nn.Linear)]
                assert sizes[:-1] == [WIDTH] * 4
            offset = 0
            for layer, parameter in (model.template if k else model).named_parameters():
                size = parameter.numel()
                if parameter.ndim == 2 and layer.endswith(".weight"):
                    limit = 4 if layer.startswith("mean.") else 2
                    matrices = (model.particles[:, offset:offset+size].reshape(k, *parameter.shape)
                                if k else parameter[None])
                    for particle, value in enumerate(torch.linalg.svdvals(matrices.detach().double())[:, 0]):
                        assert value <= limit + 1e-5, (n, name, layer, value)
                        norms.append((n, name, particle, layer, limit, float(value)))
                offset += size
            history = []

            def record(mean, variance):
                assert (variance > 0).all()
                pit = ndtr((truth - mean) / np.sqrt(variance)).mean(0)
                pit = np.clip(pit, np.nextafter(0., 1.), np.nextafter(1., 0.))
                ce = np.abs((pit[..., None] <= Q).mean(1) - Q).mean(1)
                rmse = np.sqrt(((mean.mean(0) - truth)**2).mean(1))
                history.append((rmse, ce))

            terminal_prediction(path, k, x, yn, grid, on_distribution=record)
            for step, (rmse, ce) in enumerate(history, 1):
                for j, region in enumerate(REGIONS):
                    rows.append((n, name, region, step, rmse[j], ce[j]))
    keys = ["N", "method", "region"]
    data = pd.DataFrame(rows, columns=keys + ["step", "mean_rmse", "mean_ce"])
    assert len(data) == 7200 and np.isfinite(data[["mean_rmse", "mean_ce"]]).all().all()
    data.to_csv(RESULT / "by_step.csv", index=False)
    limits = pd.DataFrame(norms, columns=["N", "method", "particle", "layer", "limit", "norm"])
    limits.to_csv(RESULT / "norms.csv", index=False)
    print(limits.groupby(["method","limit"]).norm.agg(["max","count"]))
    summary = pd.concat([data[data.step >= start].groupby(keys)[["mean_rmse", "mean_ce"]]
                         .mean().reset_index().assign(start=start) for start in [1, 51]])
    for metric in ("rmse", "ce"):
        plot(summary, metric, RESULT)
        assert plt.imread(RESULT / f"mean_grid_{metric}.png").ndim == 3
    old = pd.read_csv(BASELINE / "comparison.csv")
    columns = keys + ["start", "mean_rmse", "mean_ce"]
    comparison = summary.merge(old[columns], on=keys + ["start"], suffixes=("_32", "_64"),
                               validate="one_to_one")
    assert len(comparison) == 48
    for metric in ("rmse", "ce"):
        current = comparison[f"mean_{metric}_32"]
        original = comparison[f"mean_{metric}_64"]
        comparison[f"{metric}_change_pct"] = 100 * (current / original - 1)
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained", sharey="row")
        for row, region in enumerate(REGIONS):
            for col, start in enumerate((1, 51)):
                ax = axes[row, col]
                subset = comparison[(comparison.region == region) & (comparison.start == start)]
                for method, group in subset.groupby("method"):
                    color = "tab:blue" if method == "Prior GP" else "tab:orange"
                    for width, style in ((32, "o-"), (64, "s--")):
                        ax.plot(group.N, group[f"mean_{metric}_{width}"], style, color=color,
                                label=f"{method} | {width}", markersize=5)
                ax.set(xscale="log", xticks=COUNTS, xticklabels=COUNTS,
                       title=f"{region}  /  Updates {start}–300")
                if row == 1:
                    ax.set_xlabel("Training trajectories")
                if col == 0:
                    ax.set_ylabel("Mean grid CE" if metric == "ce" else r"Mean grid RMSE (deg/s$^2$)")
                ax.grid(alpha=.2)
        fig.legend(*axes[0,0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
        path = RESULT / f"width_comparison_{metric}.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        assert plt.imread(path).ndim == 3
    comparison.to_csv(RESULT / "comparison.csv", index=False)
    print(comparison[comparison.start == 51].round(5).to_string(index=False))


if __name__ == "__main__":
    train()
    evaluate()

"""Mean post-update grid RMSE for the saved mirror pair."""
from scipy.spatial import cKDTree
from left_halfplane_terminal_grid import (
    OUT, DEST, REGIONS, STEPS, COUNTS, WingRock, terminal_prediction, np, pd, plt,
)

OUTPUT = DEST / "online_600"
MODELS = [
    ("Prior GP", 0, "left_halfplane_h25_no_hyperprior_both_trained_3000_steps"),
    ("PACOH-GP", 10, "left_halfplane_h25_initial_covariance_3000_steps"),
]


def plot(summary, metric="rmse", output=OUTPUT):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, layout="constrained")
    for start, ax in zip((1, 51), axes):
        for (method, region), group in summary[summary.start == start].groupby(["method", "region"]):
            ax.plot(group.N, group[f"mean_{metric}"], "o-" if region == REGIONS[0] else "s--",
                    color="tab:blue" if method == "Prior GP" else "tab:orange",
                    label=f"{method} | {region}")
        ax.set(xscale="log", yscale="log", xticks=COUNTS, xticklabels=COUNTS,
               xlabel="Training trajectories", title=f"Updates {start}–300")
        ax.grid(alpha=.22, which="both")
    axes[0].set_ylabel("Mean grid CE" if metric == "ce" else r"Mean grid RMSE (deg/s$^2$)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(output / f"mean_grid_{metric}.png", dpi=210)
    plt.close(fig)


def main():
    OUTPUT.mkdir(exist_ok=True)
    with np.load(DEST / "experiment.npz") as saved:
        x, yn, a = (saved[key] for key in ("x", "yn", "a"))
    with np.load(OUT / "training.npz") as saved:
        train = saved["x"]
    angles = np.linspace(0, 2.5, 16)[1:]
    rate = np.linspace(-6, 6, 40)
    right = np.stack(np.meshgrid(angles, rate), -1).reshape(-1, 2)
    grid = np.stack((-right, right))
    assert grid.shape == (2, 600, 2) and np.all(grid[..., 0] != 0)
    plant = WingRock()
    plant.set_W(a)
    truth = np.stack([plant.uncertainty(g)[0].ravel() for g in grid])
    np.savez_compressed(OUTPUT / "grid.npz", grid=grid, truth=truth)
    rows, diagnostics = [], []
    for n in COUNTS:
        points = train[:n].reshape(-1, 2)
        for method, k, folder in MODELS:
            path = OUT.parent / folder / "checkpoints" / f"n{n}_k{k}.pt"
            history = []
            final = terminal_prediction(path, k, x, yn, grid, on_update=history.append)
            predictions = np.stack(history)
            np.testing.assert_allclose(predictions[-1].mean(0), final, atol=1e-10)
            for j, region in enumerate(REGIONS):
                errors = predictions[:, :, j] - truth[j]
                mixture = errors.mean(1)
                rmse = np.sqrt(np.mean(mixture**2, axis=1))
                for step, value in enumerate(rmse, 1):
                    rows.append((n, method, region, step, value))
                pool = points[(points[:, 0] < 0) == (j == 0)]
                scale = np.array([.1, .25])
                counts = cKDTree(pool / scale).query_ball_point(
                    grid[j] / scale, 1, p=np.inf, return_length=True
                )
                late = errors[50:]
                mse = np.mean(mixture[50:]**2)
                spread = np.var(late, axis=1).mean()
                np.testing.assert_allclose(mse + spread, np.mean(late**2))
                members = np.sqrt(np.mean(late**2, axis=2)).mean(0)
                shared = np.mean(mixture[50:]**2, axis=0)
                diagnostics.append(dict(N=n, method=method, region=region,
                    empty=int((counts == 0).sum()), empty_SSE_fraction=shared[counts == 0].sum()/shared.sum(),
                    best_member=members.min(), mean_member=members.mean(),
                    mixing_reduction=spread/(mse+spread),
                    early=rmse[:50].mean(), late=rmse[50:].mean(), last=rmse[-1]))
    frame = pd.DataFrame(rows, columns=["N", "method", "region", "step", "RMSE"])
    assert len(frame) == 24 * STEPS and np.isfinite(frame.RMSE).all()
    frame.to_csv(OUTPUT / "by_step.csv", index=False)
    diag = pd.DataFrame(diagnostics)
    diag.to_csv(OUTPUT / "diagnostics.csv", index=False)
    summary = pd.concat([
        frame[frame.step >= start].groupby(["N", "region", "method"]).RMSE.mean()
        .reset_index(name="mean_rmse").assign(start=start) for start in (1, 51)
    ])
    summary.to_csv(OUTPUT / "mean_rmse.csv", index=False)
    print(summary.pivot(index=["N","region"], columns=["start","method"], values="mean_rmse").to_string())
    print(diag[(diag.region=="Outside R") | (diag.N==200)].to_string(index=False))
    plot(summary)
    assert plt.imread(OUTPUT / "mean_grid_rmse.png").ndim == 3


if __name__ == "__main__":
    main()

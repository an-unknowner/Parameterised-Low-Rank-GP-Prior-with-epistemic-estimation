"""Paired Wingrock identification and frozen posterior grid evaluation."""
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from left_halfplane_task_count import OUT, COUNTS, np, pd, plt, torch, training
from expanded_region_curves import get_model
from models.wingrock.wing_rock import WingRock

DEST = OUT.parent / "left_halfplane_terminal_grid"
STEPS = 300
REGIONS = ("Inside R", "Outside R")


def rollout(cfg, a, q):
    plant = WingRock(delta_t=cfg.dt, tau=cfg.tau)
    plant.set_W(a)
    rate = np.gradient(q, cfg.dt)
    acceleration = np.gradient(rate, cfg.dt)
    delta = plant.uncertainty(np.column_stack((q, rate)))[0].ravel()
    actuator = (acceleration - delta) / plant.L
    plant.theta, plant.p, plant.v = q[0], rate[0], actuator[0]
    feedforward = actuator[:-1] + cfg.tau * np.diff(actuator) / cfg.dt
    records = []
    for i, base in enumerate(feedforward):
        correction = (30 * (q[i] - plant.theta) + 12 * (rate[i] - plant.p)
                      + 3 * (actuator[i] - plant.v))
        u = base + correction / plant.L
        angle, p, _, y, _, _ = plant.update(u)
        records.append((angle, p, y, u))
    return np.asarray(records)


def generate(cfg, a, rng):
    # Smooth alternating sweeps with different speeds and reversal locations.
    probes = np.stack(np.meshgrid(np.linspace(.3, 2, 25), np.linspace(-5, 5, 31)), -1).reshape(-1, 2)
    scale = np.array([1.7, 10])
    best = np.inf
    for _ in range(1200):
        speeds = rng.permutation([1.1, 1.65, 2.1, 2.65, 3.25, 3.8, 4.35, 4.9, 4.95, 3.4, 2.4, 4.5])
        levels = np.where(np.arange(13) % 2, 2 - rng.uniform(0, .22, 13),
                          .3 + rng.uniform(0, .22, 13))
        times = np.r_[0, np.cumsum(np.abs(np.diff(levels)) / speeds)]
        if times[-1] < STEPS * cfg.dt:
            continue
        q = np.interp(np.arange(STEPS + 1) * cfg.dt, times, levels)
        q = gaussian_filter1d(q, 2.6)
        q = .32 + 1.66 * (q - q.min()) / np.ptp(q)
        q = np.r_[np.repeat(q[0], 15), q]
        q = gaussian_filter1d(q, 1.6)
        proposal = np.column_stack((q, np.gradient(q, cfg.dt)))
        if np.abs(proposal[:, 1]).max() > 5.07:
            continue
        trace = rollout(cfg, a, q)[-STEPS:]
        if not (np.all((trace[:, 0] >= .3) & (trace[:, 0] <= 2)) and np.max(abs(trace[:, 1])) <= 5):
            continue
        distance = cKDTree(trace[:, :2] / scale).query(probes / scale)[0]
        speed_gap = 5 - min(trace[:, 1].max(), -trace[:, 1].min())
        score = distance.mean() + .25 * distance.max() + .05 * speed_gap
        if score < best:
            best, selected = score, q
    if not np.isfinite(best):
        raise RuntimeError("No feasible sweep")
    pair = np.stack([rollout(cfg, a, sign * selected)[-STEPS:] for sign in (-1, 1)])
    np.testing.assert_allclose(pair[0, :, :2], -pair[1, :, :2], atol=1e-9)
    return pair


@torch.inference_mode()
def terminal_prediction(path, k, x, yn, grid, *, on_update=None, on_distribution=None):
    model, (xc, xs, yc, ys, sd) = get_model(path, k)
    inputs = torch.as_tensor(np.concatenate((x, grid), axis=1), dtype=torch.float32)
    normalized = (inputs - xc) / xs
    outputs = model.outputs(normalized) if k else (v.unsqueeze(0) for v in model(normalized))
    offset, features = (v.double().numpy() for v in outputs)
    offset = offset[..., 0]
    residual = (yn - float(yc)) / float(ys) - offset[:, :, :STEPS]
    rank = features.shape[-1]
    weights = np.zeros((*features.shape[:2], rank))
    cov = np.broadcast_to(np.eye(rank), (*weights.shape, rank)).copy()
    variance = float(sd)**2
    for i in range(STEPS):
        f = features[:, :, i]
        cf = (cov @ f[..., None])[..., 0]
        gain = cf / (variance + (cf * f).sum(-1))[..., None]
        weights += gain * (residual[:, :, i] - (f * weights).sum(-1))[..., None]
        cov -= gain[..., :, None] * cf[..., None, :]
        cov = (cov + cov.swapaxes(-1, -2)) / 2
        if on_update is not None or on_distribution is not None:
            prediction = offset[:, :, STEPS:] + np.einsum(
                "kbgr,kbr->kbg", features[:, :, STEPS:], weights
            )
            physical_mean = prediction * float(ys) + float(yc)
            if on_update is not None:
                on_update(physical_mean)
            if on_distribution is not None:
                query = features[:, :, STEPS:]
                latent_var = ((query @ cov) * query).sum(-1) * float(ys)**2
                on_distribution(physical_mean, latent_var)
    # Check the sequential posterior against a separate batch solution.
    design = features[:, :, :STEPS]
    transpose = design.swapaxes(-1, -2)
    batch = np.linalg.solve(transpose @ design + variance * np.eye(rank),
                            transpose @ residual[..., None])
    np.testing.assert_allclose(weights, batch[..., 0], atol=1e-6, rtol=1e-6)
    prediction = offset[:, :, STEPS:] + np.einsum("kbgr,kbr->kbg", features[:, :, STEPS:], weights)
    return prediction.mean(0) * float(ys) + float(yc)


def main():
    DEST.mkdir(exist_ok=True)
    cfg = training.build_config()
    rng = np.random.default_rng(42020)
    a = np.repeat(rng.normal(1, cfg.std_a, 2), 3).reshape(-1, 1)
    pair = generate(cfg, a, rng)
    x, y = pair[..., :2], pair[..., 2]
    yn = y + rng.normal(0, float(cfg.stdM.item()), STEPS)
    print("ranges", x.min(1), x.max(1), "a", a.ravel())
    rate = np.linspace(-6, 6, 121)
    grid = np.stack([np.stack(np.meshgrid(np.linspace(lo, hi, 51), rate), -1).reshape(-1, 2)
                     for lo, hi in [(-2.5, 0), (0, 2.5)]])
    plant = WingRock(delta_t=cfg.dt, tau=cfg.tau)
    plant.set_W(a)
    truth = np.stack([plant.uncertainty(g)[0].ravel() for g in grid])
    rows, predictions = [], {}
    for n in COUNTS:
        for name, k, folder in (
            ("Prior GP", 0, "left_halfplane_h25_no_hyperprior_both_trained_3000_steps"),
            ("PACOH-GP", 10, "left_halfplane_h25_initial_covariance_3000_steps"),
        ):
            path = OUT.parent / folder / "checkpoints" / f"n{n}_k{k}.pt"
            estimate = terminal_prediction(path, k, x, yn, grid)
            predictions[f"n{n}_k{k}"] = estimate
            for region, error in zip(REGIONS, estimate - truth):
                rows.append(dict(N=n, method=name, region=region, RMSE=np.sqrt(np.mean(error**2))))
    df = pd.DataFrame(rows)
    assert len(df) == 24 and np.isfinite(df.RMSE).all()
    df.to_csv(DEST / "rmse.csv", index=False)
    print(df.pivot(index=["N", "region"], columns="method", values="RMSE").to_string())
    np.savez_compressed(DEST / "experiment.npz", x=x, y=y, yn=yn, u=pair[..., 3], a=a,
                        dt=cfg.dt, grid=grid, truth=truth, **predictions)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, layout="constrained")
    for ax, states, g, region in zip(axes, x, grid, REGIONS):
        ax.scatter(*g.T, s=1, c="#ccd4dc", linewidths=0)
        ax.plot(*states.T, color="#617987", lw=.9)
        points = ax.scatter(*states.T, c=np.arange(1, STEPS+1), cmap="viridis", s=10)
        ax.set(xlim=(g[:, 0].min(), g[:, 0].max()), ylim=(-6, 6), title=region, xlabel="Roll angle (deg)")
    axes[0].set_ylabel("Roll rate (deg/s)")
    fig.colorbar(points, ax=axes, label="Observation index")
    fig.savefig(DEST / "trajectories.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for (method, region), group in df.groupby(["method", "region"]):
        ax.plot(group.N, group.RMSE, "o-" if region == REGIONS[0] else "s--",
                color="tab:blue" if method == "Prior GP" else "tab:orange",
                label=f"{method} | {region}")
    ax.set(xscale="log", yscale="log", xticks=COUNTS, xticklabels=COUNTS,
           xlabel="Training trajectories", ylabel=r"Terminal grid RMSE (deg/s$^2$)")
    ax.grid(alpha=.2)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(DEST / "grid_rmse.png", dpi=200)
    plt.close(fig)
    for filename in ("trajectories.png", "grid_rmse.png"):
        assert plt.imread(DEST / filename).ndim == 3


if __name__ == "__main__":
    main()

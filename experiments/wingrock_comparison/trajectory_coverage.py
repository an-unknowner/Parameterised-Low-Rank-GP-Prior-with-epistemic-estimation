"""Compare Wingrock models with different numbers of uncertainty-sampled trajectories."""
import json

from data_coverage import COUNTS, evaluate, np, pd, plt, torch, training
from methods.full_bayesian.data import Data_Gen


SEED = 101
STEPS = 1000
BATCH = 50


def generate(cfg):
    np.random.seed(SEED)
    generator = Data_Gen(cfg)
    if cfg.dataset == "rand":
        settings = dict(max_step=cfg.max_step, alpha=0.5, theta0=0.0)
    else:
        settings = dict(freq=cfg.train_freq, phase=cfg.train_phase, bias=cfg.train_bias)
    traces = [generator.collect_data(duration=cfg.train_time, amp=cfg.train_amp,
                                     std_a=cfg.std_a, **settings) for _ in range(COUNTS[-1])]
    return {key: np.stack([task[key] for task in traces]) for key in traces[0]}


def fit(data, count, particles, batches, noise, *, normalization_data=None, seed=SEED, progress_steps=STEPS, pacoh_covariance_shift=1.0, pacoh_use_hyperprior=False,
        pacoh_initial_covariance_shift=0.0, spectral_limits=None, prior_mlp_width=None, feature_rank=4):
    cfg = training.build_config()
    cfg.dx, cfg.dy, cfg.dz = 2, 1, feature_rank
    cfg.device, cfg.dropout, cfg.flag_normalize = training.device, 0, False
    cfg.task_objective, cfg.n_particles = "marginal_likelihood", particles
    if prior_mlp_width is not None:
        cfg.prior_mlp_width = prior_mlp_width
    cfg.pacoh_covariance_shift = pacoh_covariance_shift
    cfg.pacoh_use_hyperprior = pacoh_use_hyperprior
    cfg.pacoh_initial_covariance_shift = pacoh_initial_covariance_shift
    x, y = (torch.as_tensor(data[k][:count], dtype=torch.float32, device=cfg.device)
            for k in ("x", "yn"))
    norm_x, norm_y = x, y
    if normalization_data is not None:
        norm_x, norm_y = (torch.as_tensor(normalization_data[k][:count], dtype=torch.float32,
                                         device=cfg.device) for k in ("x", "yn"))
    xc, xs = norm_x.mean((0, 1)), norm_x.std((0, 1)).clamp_min(1e-6)
    yc, ys = norm_y.mean(), norm_y.std().clamp_min(1e-6)
    x, y = (x - xc) / xs, (y - yc) / ys
    cfg.stdM = torch.tensor([noise]) / ys.cpu()
    sd = cfg.stdM.to(cfg.device).reshape(())
    torch.manual_seed(seed)
    model = training.PACOH(cfg) if particles else training.LowRankPrior(cfg).to(cfg.device)
    if spectral_limits is not None:
        cfg.spectral = True
        cfg.mean_limit, cfg.feature_limit = spectral_limits
        if particles:
            optimizer = model.make_optimizer(lr=.002)
        else:
            from methods.pacoh_svgd.spectral import prior_optimizer
            optimizer = prior_optimizer(model, cfg, lr=.002)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    for step, ids in enumerate(batches, 1):
        optimizer.zero_grad(set_to_none=True)
        xx, yy = x[ids], y[ids]
        if particles:
            target, _ = model.log_target(xx, yy, count)
            score, = torch.autograd.grad(target.sum(), model.particles)
            direction, _ = training.svgd_direction(model.particles, score)
            model.particles.grad = -direction.detach()
        else:
            mean, features = model(xx)
            (-training.low_rank_log_prob(yy, mean, features, sd).mean()).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
        optimizer.step()
        if step % 200 == 0:
            print(f"N={count} K={particles} step={step}/{progress_steps}", flush=True)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    return model, (xc, xs, yc, ys, sd)


def main():
    out = training.OUT.parent / "trajectory_coverage_k10"
    out.mkdir(exist_ok=True)
    cfg = training.build_config()
    cfg.device = "cpu"
    data = generate(cfg)
    np.savez_compressed(out / "generated_training_trajectories.npz", **data)
    with training.DATASET.open("rb") as stream:
        test = training.load_legacy(stream, "full_bayesian")["test"]
    noise = float(cfg.stdM.item())
    assert data["x"].shape == (500, 750, 2)
    protocol = dict(seed=SEED, counts=COUNTS, K=10, steps=STEPS, batch_trajectories=BATCH,
                    lr=.002, rank=4, train_shape=data["x"].shape, test_shape=test["x"].shape,
                    sampling="independent Gaussian draws of two Wingrock uncertainty coefficients per trajectory",
                    std_a=cfg.std_a, reference=cfg.dataset, dt=cfg.dt, duration=cfg.train_time,
                    amplitude=cfg.train_amp, noise_sd=noise, test_dataset=str(training.DATASET),
                    evaluation="causal online predict then update")
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    rows = []
    for count in COUNTS:
        rng = np.random.default_rng(SEED)
        batches = torch.as_tensor(np.stack([rng.choice(count, BATCH, replace=False)
                                             for _ in range(STEPS)]), device=training.device)
        for particles, name in ((0, "Prior GP"), (10, "PACOH-GP")):
            model, stats = fit(data, count, particles, batches, noise)
            metrics, (prediction, between, within) = evaluate(model, stats, test, particles)
            stem = f"n{count}_k{particles}"
            torch.save(dict(model=model.state_dict(), normalization=stats), out / f"{stem}.pt")
            if particles:
                np.savez_compressed(out / f"{stem}.npz", mean=prediction,
                                    between_prior_var=between, within_gp_var=within,
                                    epistemic_var=between + within)
            rows.append(dict(trajectories=count, method=name, **metrics))
            pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
            print(rows[-1], flush=True)

    summary = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for ax, metric in zip(axes, ("RMSE", "CE", "epistemic_var")):
        for name, group in summary.dropna(subset=[metric]).groupby("method"):
            ax.plot(group.trajectories, group[metric], "o-", label=name)
        ax.set(xlabel="Training trajectories", ylabel=metric if metric != "epistemic_var"
               else "Mean epistemic variance", xticks=COUNTS)
        ax.legend()
    fig.savefig(out / "comparison.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()



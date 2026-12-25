"""Run the Wingrock training-point coverage comparison."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr

import prior_pacoh_timing as training
from evaluation import Q, lowrank_online, plt


COUNTS = (50, 100, 300, 500)


@torch.no_grad()
def evaluate(model, stats, test, particles):
    xc, xs, yc, ys, noise = stats
    x = torch.as_tensor(test["x"], dtype=torch.float32, device=xc.device)
    x = (x - xc) / xs
    model.eval()
    if particles:
        means, features = model.outputs(x)
    else:
        means, features = (value.unsqueeze(0) for value in model(x))
    means, features = (value.cpu().numpy().astype(np.float64) for value in (means, features))
    observed = np.asarray(test["yn"], dtype=np.float64)[..., 0]
    truth = np.asarray(test["y"], dtype=np.float64)[..., 0]
    center, scale, noise = map(float, (yc, ys, noise))
    normalized = (observed - center) / scale
    predictors = [
        [
            lowrank_online(f, y, m[:, 0], np.eye(f.shape[-1]), noise)
            for f, y, m in zip(particle_features, normalized, particle_means)
        ]
        for particle_features, particle_means in zip(features, means)
    ]
    mu, variance = np.moveaxis(np.asarray(predictors), 2, 0)
    assert np.isfinite(mu).all() and np.isfinite(variance).all() and (variance > 0).all()
    pit = ndtr((normalized - mu) / np.sqrt(variance)).mean(axis=0)
    between = mu.var(axis=0) * scale**2
    within = np.maximum(variance - noise**2, 0).mean(axis=0) * scale**2
    prediction = mu.mean(axis=0) * scale + center
    metrics = dict(
        RMSE=np.sqrt(np.mean((prediction - truth)**2)),
        CE=np.abs((pit[..., None] <= Q).mean(axis=(0, 1)) - Q).mean(),
    )
    if particles:
        metrics.update(epistemic_var=(between + within).mean(),
                       within_gp_var=within.mean(), between_prior_var=between.mean())
    return metrics, (prediction, between, within)


def train_chunked(count, ids, steps):
    """Accumulate the full SVGD score over task chunks to bound GPU memory."""
    torch.manual_seed(101)
    cfg = training.build_config()
    cfg.dx, cfg.dy, cfg.dz = 2, 1, 4
    cfg.device, cfg.dropout, cfg.flag_normalize = training.device, 0, False
    cfg.task_objective, cfg.n_particles = "marginal_likelihood", 10
    x, y = (torch.as_tensor(training.data[k][training.indices[:500]][:, ids],
                            dtype=torch.float32, device=cfg.device) for k in ("x", "yn"))
    xc, xs = x.mean((0, 1)), x.std((0, 1)).clamp_min(1e-6)
    yc, ys = y.mean(), y.std().clamp_min(1e-6)
    x, y = (x - xc) / xs, (y - yc) / ys
    cfg.stdM = torch.tensor([.01]) / ys.cpu()
    model = training.PACOH(cfg)
    optimizer = torch.optim.Adam([model.particles], lr=.002)
    for step in range(1, steps + 1):
        score = -model.particles.detach() / model.hyper_std**2
        for xx, yy in zip(x.split(100), y.split(100)):
            mu, features = model.outputs(xx)
            likelihood = training.low_rank_log_prob(yy, mu, features, model.noise)
            gradient, = torch.autograd.grad(likelihood.sum() / (count + 1), model.particles)
            score += gradient
        direction, _ = training.svgd_direction(model.particles, score)
        model.particles.grad = -direction.detach()
        optimizer.step()
        if step % 100 == 0:
            print(f"PACOH-GP n={count}: {step}/{steps}", flush=True)
    assert torch.isfinite(model.particles).all()
    return model, (xc, xs, yc, ys, model.noise)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.steps < 20 or args.steps % 20:
        parser.error("--steps must be a positive multiple of 20")
    out = training.OUT.parent / "data_coverage_k10"
    out.mkdir(exist_ok=True)
    with training.DATASET.open("rb") as stream:
        test = training.load_legacy(stream, "full_bayesian")["test"]

    # Random nested subsets, shared across tasks and methods and spanning the same horizon.
    order = np.random.default_rng(101).permutation(training.data["x"].shape[1])
    subsets = {n: np.sort(order[:n]).tolist() for n in COUNTS}
    protocol = dict(seed=101, steps=args.steps, K=10, train_tasks=training.indices[:500].tolist(),
                    sample_indices={str(n): ids for n, ids in subsets.items()}, test_shape=list(test["x"].shape[:2]),
                    ce_grid=Q.tolist(), prediction="online, predict before updating on each point",
                    normalization="training subset statistics shared by both methods")
    protocol_path = out / "protocol.json"
    if args.resume:
        if json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("Saved protocol differs from the requested experiment")
        rows = pd.read_csv(out / "summary.csv").to_dict("records")
    else:
        protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
        rows = []
    for count, ids in subsets.items():
        for particles, name in ((0, "Prior GP"), (10, "PACOH-GP")):
            stem = f"n{count}_k{particles}"
            checkpoint = out / f"{stem}.pt"
            if args.resume and any(row["points_per_task"] == count and row["method"] == name
                                   for row in rows):
                continue
            if particles and count >= 500:
                model, stats = train_chunked(count, ids, args.steps)
            else:
                model, stats, _, _ = training.trial(500, particles, 1, steps=args.steps,
                                                    sample_ids=np.asarray(ids))
            metrics, (prediction, between, within) = evaluate(model, stats, test, particles)
            torch.save(dict(model=model.state_dict(), normalization=stats), checkpoint)
            if particles:
                np.savez_compressed(out / f"{stem}.npz", mean=prediction,
                                    between_prior_var=between, within_gp_var=within,
                                    epistemic_var=between + within)
            rows.append(dict(points_per_task=count, method=name, **metrics))
            pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
            print(rows[-1], flush=True)

    summary = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for ax, metric, label in zip(
        axes, ("RMSE", "CE", "epistemic_var"),
        ("RMSE", "CE", "Mean epistemic variance"),
    ):
        for name, group in summary.dropna(subset=[metric]).groupby("method"):
            ax.plot(group.points_per_task, group[metric], "o-", label=name)
        ax.set(xlabel="Training points per trajectory", ylabel=label, xticks=COUNTS)
        ax.legend()
    fig.savefig(out / "comparison.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()




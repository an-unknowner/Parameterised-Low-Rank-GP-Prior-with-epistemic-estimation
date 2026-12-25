"""Paired causal EM evaluation of the Rank 6 B checkpoints."""
import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr

from methods.pacoh_svgd.online_em import OnlineEMWeights
from .online import filter_grid
from .run import HERE, load_tasks, wing


def replay(means, sd, truth):
    weights = np.empty_like(means)
    em = OnlineEMWeights(len(means), 1)
    for k, obs in enumerate(truth):
        weights[:, k] = em.probabilities[:, 0]
        em.update((obs - means[:, k, None]), sd[:, k, None]**2)
    np.testing.assert_allclose(weights.sum(0), 1.)
    np.testing.assert_allclose(weights[:, 0], 1 / len(means))
    return weights


def main():
    torch.set_num_threads(2)
    root = HERE / "outputs/rates_pwm3_gap5_mlp40x50x40x30_init05I_nohyper_p10_rank6_steps2000_sn2"
    output = root / "online_em"
    output.mkdir(exist_ok=True)
    saved = pd.read_csv(root / "process_q/online_predictions.csv").query("method=='PACOH'")
    tasks = load_tasks()
    rows, frames = [], []
    levels = np.linspace(0, 1, 20)
    for j, axis in enumerate("xyz"):
        model = wing.load_prior_checkpoint(root / "models" / f"pacoh_axis_{j}.pt", torch.device("cpu"))
        ref = saved[saved.axis == axis]
        q = ref.q.unique().item()
        for state in range(8):
            split = "ood" if state == 7 else "test"
            x, y = tasks[state, split]
            truth = y[:, j]
            baseline = ref[ref.state == state].sort_values("frame")
            np.testing.assert_allclose(truth, baseline.truth)
            mu, std = filter_grid(model, x, truth, [q])
            means, sd = mu[0], std[0]
            np.testing.assert_allclose(means.mean(0), baseline.online, atol=2e-4, rtol=1e-4)
            weights = replay(means, sd, truth)
            frame = pd.DataFrame(weights.T, columns=[f"w{i}" for i in range(len(weights))])
            frame = frame.assign(state=state, axis=axis, frame=np.arange(len(x)), truth=truth)
            cdf = ndtr((truth-means)/sd)
            for method, w in [("equal", np.full_like(weights, 1/len(weights))), ("EM", weights)]:
                pred = (w*means).sum(0)
                pit = (w*cdf).sum(0)
                frame[method] = pred
                frame[method+"_pit"] = pit
                ce = abs((pit[:,None] <= levels).mean(0)-levels).mean()
                rows.append(dict(split=split, method=method, state=state, axis=axis, q=q,
                                 rmse=np.sqrt(np.mean((truth-pred)**2)), CE=ce,
                                 coverage=np.mean(abs(2*pit-1)<=.95),
                                 effective_particles=np.mean(1/(w*w).sum(0)),
                                 peak=abs(truth-pred).max()))
            frames.append(frame)
    metrics = pd.DataFrame(rows)
    previous = pd.read_csv(HERE/"outputs/rank6_rbf/metrics.csv").query("method=='PACOHB'")
    for table in (previous, metrics.query("method=='equal'")):
        print(table.groupby("split")[["rmse","CE"]].mean())
    metrics.to_csv(output/"metrics.csv", index=False)
    pd.concat(frames, ignore_index=True).to_csv(output/"predictions.csv", index=False)
    for keys in [["split","method"],["split","axis","method"]]:
        print(metrics.groupby(keys)[["rmse","CE","coverage","effective_particles","peak"]].mean().to_string())
    print(metrics.groupby(["state","method"])[["rmse","CE"]].mean().unstack().to_string())


if __name__ == "__main__":
    main()

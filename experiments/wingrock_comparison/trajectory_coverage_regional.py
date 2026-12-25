"""Plot regional PACOH metrics for the existing Wingrock checkpoints."""
import json

import numpy as np
import pandas as pd
import torch

from data_coverage import COUNTS as BASE_COUNTS, plt, training

COUNTS = (10, *BASE_COUNTS)


METRICS = {
    "RMSE": r"RMSE [deg/s$^2$]",
    "within_gp_var": r"Within-task GP variance [(deg/s$^2$)$^2$]",
    "between_prior_var": r"Between-particle variance [(deg/s$^2$)$^2$]",
}
PHASES = {
    "prior": "Before identification (zero observations)",
    "online": "Online prediction (predict before each update)",
}


def region(x):
    theta, rate = np.moveaxis(x, -1, 0)
    return (theta >= 0.5) & (theta < 1.0) & (rate >= 0)


def load_checkpoint(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    xc, xs, yc, ys, sd = saved["normalization"]
    cfg = training.build_config()
    cfg.dx, cfg.dy, cfg.dz = 2, 1, saved.get("feature_rank", 4)
    cfg.device, cfg.dropout, cfg.flag_normalize = "cpu", 0, False
    cfg.task_objective, cfg.n_particles = "marginal_likelihood", 10
    cfg.prior_mlp_width = saved.get("prior_mlp_width")
    cfg.stdM = sd.reshape(1)
    model = training.PACOH(cfg)
    model.load_state_dict(saved["model"])
    return model.eval(), (xc, xs, yc, ys)


@torch.inference_mode()
def predict(path, x):
    model, (xc, xs, yc, ys) = load_checkpoint(path)
    prior = model.predict((x - xc) / xs)
    result = {"mean": (prior["mean"][..., 0] * ys + yc).numpy()}
    for key in ("within_gp_var", "between_prior_var"):
        result[key] = (prior[key][..., 0] * ys.square()).numpy()
    return {"prior": result}


def plot(summary, out):
    for phase, title in PHASES.items():
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
        selected = summary[summary.phase == phase]
        for ax, (key, label) in zip(axes, METRICS.items()):
            for area, points in selected.groupby("region", sort=False):
                ax.plot(points.trajectories, points[key], "o-", label=area)
            ax.set(xlabel="Training trajectories", ylabel=label, xscale="log", xticks=COUNTS, xticklabels=COUNTS)
            ax.grid(alpha=.2)
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
        axes[0].legend()
        fig.suptitle(f"Wingrock PACOH-GP (K=10) | {title}")
        fig.savefig(out / f"{phase}.png", dpi=200)
        plt.close(fig)


def main():
    source = training.OUT.parent / "trajectory_coverage_k10"
    out = source / "regional_identification"
    out.mkdir(exist_ok=True)
    with training.DATASET.open("rb") as stream:
        test = training.load_legacy(stream, "full_bayesian")["test"]
    x = torch.as_tensor(test["x"], dtype=torch.float32)
    truth = test["y"][..., 0]
    inside = region(test["x"])
    with np.load(source / "generated_training_trajectories.npz") as generated:
        train_inside = region(generated["x"])
    rows = []
    for count in COUNTS:
        estimates = predict(source / f"n{count}_k10.pt", x)
        with np.load(source / f"n{count}_k10.npz") as saved:
            estimates["online"] = {key: saved[key] for key in
                                   ("mean", "within_gp_var", "between_prior_var")}
        for key in estimates["prior"]:
            np.testing.assert_allclose(estimates["online"][key][:, 0],
                                       estimates["prior"][key][:, 0], atol=1e-7, rtol=1e-5)
        for phase, values in estimates.items():
            assert all(a.shape == truth.shape and np.isfinite(a).all() for a in values.values())
            for area, mask in (("Inside R", inside), ("Outside R", ~inside)):
                rows.append(dict(trajectories=count, phase=phase, region=area, points=int(mask.sum()),
                                 test_trajectories=int(mask.any(1).sum()),
                                 RMSE=np.sqrt(np.mean((values["mean"][mask]-truth[mask])**2)),
                                 **{key: values[key][mask].mean() for key in METRICS if key != "RMSE"}))
    summary = pd.DataFrame(rows)
    assert len(summary) == len(COUNTS) * len(PHASES) * 2
    summary.to_csv(out / "regional_metrics.csv", index=False)
    protocol = dict(region="0.5 <= theta < 1.0 deg and p >= 0 deg/s", phases=PHASES,
                    existing_training_inside={n: int(train_inside[:n].sum()) for n in COUNTS},
                    test_inside_points=int(inside.sum()), test_outside_points=int((~inside).sum()),
                    test_inside_trajectories=int(inside.any(1).sum()))
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    plot(summary, out)
    print(protocol)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()



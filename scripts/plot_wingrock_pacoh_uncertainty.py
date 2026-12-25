"""Plot Wingrock PACOH uncertainty from the saved particle-analysis grid."""
import argparse
import sys
from types import SimpleNamespace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path, help="Path to particle_analysis_data.npz")
    parser.add_argument("dataset", type=Path, help="Original training dataset.pkl")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from methods.pacoh_svgd.adapter import load_data

    train_x = np.asarray(load_data(SimpleNamespace(dataset_path=args.dataset))["train"]["x"]).reshape(-1, 2)

    with np.load(args.analysis) as data:
        points = data["grid_points"]
        means = data["grid_m"]
        variances = data["grid_kdiag"]
        trajectory = data["x"]

    theta = np.unique(points[:, 0])
    rate = np.unique(points[:, 1])
    xx, yy = np.meshgrid(theta, rate)
    np.testing.assert_array_equal(points, np.column_stack((xx.ravel(), yy.ravel())))
    if not (np.isfinite(means).all() and np.isfinite(variances).all() and (variances >= 0).all()):
        raise ValueError("Expected finite particle means and nonnegative finite kernel diagonals")

    between = means.var(axis=0)
    within = variances.mean(axis=0)
    total = between + within
    grid_limits = np.array([[theta[0], rate[0]], [theta[-1], rate[-1]]])
    lower, upper = trajectory.min(axis=0), trajectory.max(axis=0)
    padding = np.maximum(0.18 * (upper - lower), [2 * np.diff(theta)[0], 2 * np.diff(rate)[0]])
    lower = np.maximum(lower - padding, grid_limits[0])
    upper = np.minimum(upper + padding, grid_limits[1])
    visible = ((points >= lower) & (points <= upper)).all(axis=1)
    print(f"State limits: {lower} to {upper}")

    density, _, _ = np.histogram2d(train_x[:, 0], train_x[:, 1], bins=(theta, rate))
    support = density.T > 0
    theta_centers = (theta[:-1] + theta[1:]) / 2
    rate_centers = (rate[:-1] + rate[1:]) / 2

    panels = [
        (between, "Between-particle mean variance", r"\mathrm{Var}_j[m_j(x)]"),
        (variances.std(axis=0), "Kernel-diagonal disagreement", r"\mathrm{Std}_j[k_j(x,x)]"),
        (within, "Mean within-particle variance", r"\mathrm{E}_j[k_j(x,x)]"),
        (total, "Total latent variance", r"\mathrm{Var}_j[m_j(x)]+\mathrm{E}_j[k_j(x,x)]"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True, layout="constrained")
    for ax, (values, title, formula) in zip(axes.flat, panels):
        low, high = np.percentile(values[visible], [2, 98])
        im = ax.pcolormesh(theta, rate, values.reshape(xx.shape), cmap="viridis",
                           shading="auto", vmin=low, vmax=max(high, low + 1e-15))
        if support.any() and not support.all():
            ax.contour(theta_centers, rate_centers, support.astype(float),
                       levels=[0.5], colors="white", linewidths=0.55, alpha=0.8)
        ax.plot(trajectory[:, 0], trajectory[:, 1], color="#ff775c", linewidth=1.4)
        ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]),
               title=f"{title}\n${formula}$")
        fig.colorbar(im, ax=ax, extend="both", label="Output units squared")
        print(f"{title}: color limits {low:.6g} to {high:.6g}")
    for ax in axes[-1]:
        ax.set_xlabel(r"Roll angle $\theta$ (deg)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Roll rate $p$ (deg/s)")
    fig.suptitle(
        f"Wingrock PACOH prior | {means.shape[0]} particles\n"
        "Coral: test trajectory | White: training coverage | Color limits: local 2nd–98th percentiles"
    )
    output = args.analysis.with_name("wingrock_pacoh_uncertainty_2d")
    fig.savefig(output.with_suffix(".png"), dpi=220)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()


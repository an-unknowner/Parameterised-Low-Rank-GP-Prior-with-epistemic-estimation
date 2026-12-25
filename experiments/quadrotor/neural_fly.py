"""Neural-Fly DAIML features and causal RLS on the quadrotor benchmark."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .run import HERE, INPUT_NAMES, balanced, load_tasks


class Features(nn.Sequential):
    def __init__(self, rank):
        super().__init__(nn.Linear(31, 50), nn.ReLU(), nn.Linear(50, 60),
                         nn.ReLU(), nn.Linear(60, 50), nn.ReLU(), nn.Linear(50, rank - 1))

    def forward(self, x):
        learned = super().forward(x)
        return torch.cat((learned, torch.ones_like(learned[..., :1])), dim=-1)


def fit(x, y, rank, steps):
    model = Features(rank)
    classifier = nn.Sequential(nn.Linear(rank, 20), nn.ReLU(), nn.Linear(20, 7))
    feature_opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    class_opt = torch.optim.Adam(classifier.parameters(), lr=5e-4)
    for step in range(steps):
        if step % 7 == 0:
            order = torch.randperm(7)
        state = order[step % 7]
        support, query = torch.randperm(x.shape[1])[:192].split((64, 128))
        phi = model(x[state, support])
        gram = phi.T @ phi + 1e-3 * torch.eye(rank)
        weights = torch.linalg.solve(gram, phi.T @ y[state, support])
        weights = weights * (10 / weights.norm().clamp_min(10))
        features = model(x[state, query])
        labels = state.expand(len(query))
        regression = F.mse_loss(features @ weights, y[state, query])
        feature_opt.zero_grad()
        (regression - 0.01 * F.cross_entropy(classifier(features), labels)).backward()
        feature_opt.step()
        class_opt.zero_grad()
        F.cross_entropy(classifier(model(x[state, query]).detach()), labels).backward()
        class_opt.step()
        with torch.no_grad():
            for layer in model:
                if isinstance(layer, nn.Linear):
                    layer.weight.div_(torch.linalg.matrix_norm(layer.weight, ord=2).clamp_min(1))
    return model.eval()


def rls(features, targets, initial, forgetting):
    weights = initial.copy()
    covariance = np.eye(features.shape[1])
    predictions = np.empty_like(targets)
    for k, (phi, target) in enumerate(zip(features, targets)):
        predictions[k] = phi @ weights
        projected = covariance @ phi
        gain = projected / (forgetting + phi @ projected)
        weights += np.outer(gain, target - predictions[k])
        covariance = (covariance - np.outer(gain, projected)) / forgetting
        covariance = (covariance + covariance.T) / 2
    return predictions


def rmse(errors):
    return np.sqrt(np.mean(errors ** 2, axis=0))


def plot(curves, output, forgetting):
    fig, axes = plt.subplots(3, 2, figsize=(13, 8), sharex="col", sharey="row",
                             layout="constrained")
    styles = {
        "Measured": ("#687582", "-", 1.0),
        "Neural-Fly + RLS": ("#00778d", "-", 1.4),
        "PriorGP": ("#c95d27", "--", 1.0),
        "PACOH": ("#80569c", ":", 1.2),
    }
    for j, axis in enumerate("xyz"):
        for col, panel in enumerate(axes[j]):
            for name, samples in curves.items():
                color, line, width = styles[name]
                panel.plot(np.arange(len(samples)) / 20, samples[:, j], label=name,
                           color=color, ls=line, lw=width)
            panel.grid(alpha=.2)
            if col:
                panel.set_xlim(40, 55)
            else:
                panel.axvspan(40, 55, color="#00778d", alpha=.09)
                panel.set_ylabel(f"{axis.upper()} (m/s²)")
            if j == 2:
                panel.set_xlabel("Trajectory time (s)")
    axes[0, 0].set_title("Full trajectory")
    axes[0, 1].set_title("40–55 s detail")
    axes[0, 0].legend(ncol=2, frameon=False)
    fig.suptitle(f"State 7 · Rank 6 · Neural-Fly RLS λ = {forgetting:g}")
    for ext in ("png", "pdf"):
        fig.savefig(output / f"state7_online.{ext}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--no-forgetting", action="store_true", help="Replay saved model with standard RLS")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    tasks = load_tasks()
    if args.no_forgetting:
        root = HERE / "outputs" / f"neural_fly_rank6_steps{args.steps}"
        checkpoint = torch.load(root / "model.pt", map_location="cpu", weights_only=False)
        assert checkpoint["inputs"] == INPUT_NAMES
        model = Features(checkpoint["rank"])
        model.load_state_dict(checkpoint["model"])
        model.eval()
        x_mean, x_std = checkpoint["x_mean"], checkpoint["x_std"]
        y_mean, y_std = checkpoint["y_mean"], checkpoint["y_std"]
        initial = checkpoint["initial"]
        forgetting = 1.0
        output = root / "no_forgetting"
        output.mkdir(exist_ok=True)
        evaluation = {}
        with torch.no_grad():
            for key, (inputs, truth) in tasks.items():
                if key[1] in ("test", "ood"):
                    query = torch.tensor((inputs - x_mean) / x_std, dtype=torch.float32)
                    evaluation[key] = model(query).double().numpy(), truth
    else:
        x, y = balanced(tasks, "train")
        x_mean, x_std = x.mean((0, 1)), x.std((0, 1)).clip(1e-8)
        y_mean, y_std = y.mean((0, 1)), y.std((0, 1)).clip(1e-8)

        def normalize(inputs):
            return torch.tensor((inputs - x_mean) / x_std, dtype=torch.float32)

        targets = torch.tensor((y - y_mean) / y_std, dtype=torch.float32)
        rank = 6
        model = fit(normalize(x), targets, rank, args.steps)
        with torch.no_grad():
            train_phi = model(normalize(x)).double().numpy().reshape(-1, rank)
            initial = np.linalg.solve(train_phi.T @ train_phi + .1 * np.eye(rank),
                                      train_phi.T @ targets.numpy().reshape(-1, 3))
            evaluation = {
                key: (model(normalize(inputs)).double().numpy(), truth)
                for key, (inputs, truth) in tasks.items() if key[1] != "train"
            }

        def predict(features, truth, forgetting):
            return rls(features, (truth - y_mean) / y_std, initial, forgetting) * y_std + y_mean

        candidates = (1., .999, .995, .99, .98, .95)
        validation = {
            factor: np.mean([rmse(predict(phi, truth, factor) - truth)
                             for (_, split), (phi, truth) in evaluation.items()
                             if split == "validation"])
            for factor in candidates
        }
        forgetting = min(validation, key=validation.get)
        output = HERE / "outputs" / f"neural_fly_rank6_steps{args.steps}"
        output.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=model.state_dict(), rank=rank, steps=args.steps, seed=42,
                        inputs=INPUT_NAMES, x_mean=x_mean, x_std=x_std, y_mean=y_mean,
                        y_std=y_std, initial=initial, forgetting=forgetting,
                        validation=validation), output / "model.pt")
    baseline = next(HERE.glob("outputs/rates_pwm3_gap5_*_rank6_steps2000/online_predictions.csv"))
    previous = pd.read_csv(baseline)
    rows = []
    for state in [0, 1, 2, 3, 4, 5, 7]:
        split = "ood" if state == 7 else "test"
        phi, truth = evaluation[state, split]
        normalized = (truth - y_mean) / y_std
        online = rls(phi, normalized, initial, forgetting) * y_std + y_mean
        np.testing.assert_allclose(online[0], (phi[0] @ initial) * y_std + y_mean)
        curves = {"Measured": truth, "Neural-Fly + RLS": online}
        for method in ("PriorGP", "PACOH"):
            group = previous[(previous.state == state) & (previous.method == method)]
            measured = group.pivot(index="frame", columns="axis", values="truth")
            np.testing.assert_array_equal(measured.index, np.arange(len(truth)))
            np.testing.assert_allclose(measured, truth)
            curves[method] = group.pivot(index="frame", columns="axis", values="online").to_numpy()
        if state == 7:
            plot(curves, output, forgetting)
        for j, axis in enumerate("xyz"):
            rows.append(pd.DataFrame({name: values[:, j] for name, values in curves.items()})
                        .assign(state=state, split=split, axis=axis, frame=np.arange(len(truth))))
    data = pd.concat(rows, ignore_index=True)
    methods = ["PriorGP", "PACOH", "Neural-Fly + RLS"]
    assert np.isfinite(data[methods]).all().all()
    data.to_csv(output / "predictions.csv", index=False)
    errors = data[methods].sub(data.Measured, axis=0)
    scores = errors.pow(2).groupby([data.split, data.state, data.axis]).mean().pow(.5)
    scores.to_csv(output / "metrics.csv")
    summary = scores.groupby(level=["split", "axis"]).mean().stack().unstack("axis")
    summary.index.names = ["split", "method"]
    summary["avg"] = summary.mean(axis=1)
    summary.to_csv(output / "summary.csv")
    print(summary.to_string(), forgetting)
    print(scores.groupby(level="state").mean())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    colors = ["#c95d27", "#80569c", "#00778d"]
    for panel, split, title in zip(axes, ["test", "ood"], ["States 0–5 · Held-out segments", "State 7 · Unseen condition"]):
        for k, name in enumerate(methods):
            bars = panel.bar(np.arange(4) + (k-1)*.26, summary.loc[(split, name)].values,
                             width=.25, label=name, color=colors[k])
            panel.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
        panel.set_xticks(range(4), ["X", "Y", "Z", "Mean"])
        panel.set_title(f"{title} · λ = {forgetting:g}")
        panel.set_ylim(0, .8)
        panel.grid(axis="y", alpha=.17)
        panel.set_axisbelow(True)
    axes[0].set_ylabel("Online RMSE (m/s²)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .9))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"comparison.{ext}", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(6, 3, figsize=(16, 14), sharex=True, sharey="col")
    for (state, axis), group in data[data.split == "test"].groupby(["state", "axis"]):
        panel = axes[state, "xyz".index(axis)]
        for name, color, style in zip(["Measured"] + methods, ["#404b54"] + colors, ["-", "--", ":", "-"]):
            panel.plot(group.frame / 20, group[name], style, color=color, lw=1, label=name)
        panel.grid(alpha=.16)
        if state == 0:
            panel.set_title(axis.upper() + " (m/s²)")
        if axis == "x":
            panel.set_ylabel(f"State {state}")
        if state == 5:
            panel.set_xlabel("Time (s)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .97))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"states0_5.{ext}", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()


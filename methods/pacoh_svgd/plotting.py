"""PACOH 粒子诊断：函数、平均先验、二维分歧与混合预测及理论对比。"""

import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.special import ndtr
from torch.func import functional_call, vmap

from methods.full_bayesian import res


@torch.no_grad()
def particle_functions(model, x):
    """物理输入 x:(N,2) -> m:(K,N), phi:(K,N,r), P:(K,r,r), F:(K,N,r)。"""
    normalized = (x - model.x_center) / model.x_scale
    mean, features = model.outputs(normalized)
    params = {}
    offset = 0
    for name, shape, count in model.layout:
        params[name] = model.particles[:, offset : offset + count].reshape(
            model.cfg.n_particles, *shape
        )
        offset += count
    phi_params = {
        name[len("ker.phi.") :]: value
        for name, value in params.items()
        if name.startswith("ker.phi.")
    }
    p_params = {
        name[len("ker.P0_param.") :]: value
        for name, value in params.items()
        if name.startswith("ker.P0_param.")
    }
    # 原始 phi 与 LowRankPrior 返回的 F 不同；分别调用原模块，支持完整非对角 P。
    phi = vmap(lambda values: functional_call(model.template.ker.phi, values, (normalized,)))(
        phi_params
    )
    covariance = vmap(lambda values: functional_call(model.template.ker.P0_param, values, ()))(
        p_params
    )
    # 为直观展示，保持 phi 原始尺度，将输出单位变换吸收到 P 中：P_phys=s_y² P。
    mean = mean.double().squeeze(-1) * model.y_scale + model.y_center
    identity = torch.eye(covariance.shape[-1], dtype=covariance.dtype, device=covariance.device)
    covariance = (covariance + model.covariance_shift * identity).double() * model.y_scale.square()
    features = features.double() * model.y_scale
    return tuple(v.cpu().numpy() for v in (mean, phi, covariance, features))


def mixture_quantiles(means, variances, probabilities=(0.025, 0.975)):
    """等权高斯混合逐点分位数；(K,N) -> (len(probabilities),N)，不是正态矩匹配。"""
    means, variances = np.asarray(means), np.asarray(variances)
    std = np.sqrt(np.maximum(variances, 1e-16))
    answers = []
    for probability in probabilities:
        lower = (means - 10 * std).min(axis=0)
        upper = (means + 10 * std).max(axis=0)
        for _ in range(60):
            middle = (lower + upper) / 2
            cdf = ndtr((middle[None, :] - means) / std).mean(axis=0)
            lower = np.where(cdf < probability, middle, lower)
            upper = np.where(cdf >= probability, middle, upper)
        answers.append((lower + upper) / 2)
    return np.asarray(answers)


def _style(ax, xlabel="Time (s)", ylabel=None):
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)


@torch.no_grad()
def plot_wingrock(cfg):
    from .adapter import load_data, predictor

    output = Path(cfg.pics_path)
    output.mkdir(parents=True, exist_ok=True)
    model = predictor(cfg)
    dataset = load_data(cfg)
    results = {}
    for name in ("predict", "epistemic"):
        with Path(cfg.log_path).with_name(name + ".pkl").open("rb") as stream:
            results[name] = pickle.load(stream)
    prior, posterior = results["epistemic"], results["predict"]
    i = min(cfg.trajectory_id, len(prior["mean"]) - 1)
    t = np.asarray(dataset["test"]["t"][i]).reshape(-1)
    x_np = np.asarray(prior["x"][i])
    x = torch.as_tensor(x_np, device=cfg.device, dtype=torch.float32)
    system = dataset["sys"]
    system.reset_W()
    nominal = np.asarray(system.uncertainty(x_np)[0]).reshape(-1)
    # 复用数据生成模型：两组相关参数乘子，std_a=0.5，不是给定常数参数的零方差。
    cov_theory = res.cal_cov_theory(system, model.cfg.std_a, x_np)
    means, phis, matrices, features = particle_functions(model, x)
    kernels = features @ features.transpose(0, 2, 1)  # (K,N,N)，仅在选中轨迹绘图时构造。
    # F 和原始 phi 来自 float32 前传，近零协方差用绝对容差覆盖舍入误差。
    np.testing.assert_allclose(
        kernels, phis @ matrices @ phis.transpose(0, 2, 1), rtol=2e-5, atol=5e-7
    )
    np.testing.assert_allclose(means, prior["particle_means"][:, i, :, 0], rtol=1e-6, atol=1e-7)
    mean_average, kernel_average = means.mean(axis=0), kernels.mean(axis=0)
    variance_average = np.diag(kernel_average)
    k, n, rank = phis.shape
    colors = plt.get_cmap("tab10")(np.arange(k) % 10)
    figures = {}

    # 1. 所有粒子沿同一测试轨迹的 m(x) 与原始 phi(x)；基函数编号在粒子间不唯一。
    rows = int(np.ceil((rank + 2) / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(12, 3.1 * rows), constrained_layout=True)
    axes = np.asarray(axes).reshape(-1)
    for j in range(k):
        axes[0].plot(t, means[j], color=colors[j], label=f"Particle {j+1}", lw=1.3)
        for d in range(rank):
            axes[d + 1].plot(t, phis[j, :, d], color=colors[j], lw=1.3)
    axes[0].plot(t, nominal, "k--", lw=2, label="Nominal m(x)")
    axes[0].set_title(r"Particle prior mean $m_j(x(t))$")
    axes[0].legend(ncol=3, fontsize=7)
    for d in range(rank):
        axes[d + 1].set_title(rf"Raw basis $\phi_{{j,{d+1}}}(x(t))$")
    for ax in axes[: rank + 1]:
        _style(ax)
    axes[rank + 1].plot(x_np[:, 0], x_np[:, 1], color="black")
    axes[rank + 1].scatter(x_np[0, 0], x_np[0, 1], marker="o", label="Start")
    axes[rank + 1].set_title(f"Test trajectory {i}: x=(theta,p)")
    _style(axes[rank + 1], "theta (deg)", "p (deg/s)")
    axes[rank + 1].legend()
    for ax in axes[rank + 2 :]:
        ax.set_visible(False)
    fig.suptitle("1. Particle functions (raw phi; output scaling is absorbed into P)")
    figures["01_particle_functions"] = fig

    # 2. 直接平均各粒子的函数和核，不先平均参数/phi；此处不加入 Var_j[m_j]。
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    axes[0, 0].plot(t, nominal, "k--", label="Nominal m(x)")
    axes[0, 0].plot(t, mean_average, label="Average particle m(x)")
    axes[0, 0].set_title("Mean comparison")
    axes[0, 1].plot(t, np.diag(cov_theory), "k--", label="Theory k(x,x)")
    axes[0, 1].plot(t, variance_average, label="Average particle k(x,x)")
    axes[0, 1].set_title("Kernel diagonal comparison")
    axes[0, 2].plot(t, mean_average - nominal, label="Mean error")
    axes[0, 2].plot(t, variance_average - np.diag(cov_theory), label="Kernel-diagonal error")
    axes[0, 2].set_title("Direct-average errors (different units)")
    for ax in axes[0]:
        _style(ax)
        ax.legend(fontsize=8)
    limit = max(np.max(np.abs(cov_theory)), np.max(np.abs(kernel_average)))
    diff = kernel_average - cov_theory
    for ax, values, title, vmax in zip(
        axes[1],
        [cov_theory, kernel_average, diff],
        ["Theory K(X,X)", "Average particle K(X,X)", "Average K - theory K"],
        [limit, limit, max(np.max(np.abs(diff)), 1e-12)],
    ):
        im = ax.pcolormesh(t, t, values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
        fig.colorbar(im, ax=ax, label="Covariance")
        ax.set(title=title, xlabel="Time (s)", ylabel="Time (s)")
    fig.suptitle("2. Direct averages: mean(m_j) and mean(phi_j P_j phi_j^T)")
    figures["02_average_prior_vs_nominal"] = fig

    # 3. 二维平面只计算对角核，每批 512 点，避免构造网格上的 N×N 协方差。
    theta = np.linspace(-4, 4, 101)
    rate = np.linspace(-10, 10, 101)
    xx, yy = np.meshgrid(theta, rate)
    points = np.stack([xx.ravel(), yy.ravel()], axis=-1)
    grid_means, grid_kdiag = [], []
    for start in range(0, len(points), 512):
        batch = torch.as_tensor(points[start : start + 512], device=cfg.device, dtype=torch.float32)
        gm, gf = model.outputs((batch - model.x_center) / model.x_scale)
        grid_means.append((gm.double().squeeze(-1) * model.y_scale + model.y_center).cpu().numpy())
        grid_kdiag.append((gf.double().square().sum(-1) * model.y_scale.square()).cpu().numpy())
    gm = np.concatenate(grid_means, axis=1)  # (K,G)
    gv = np.concatenate(grid_kdiag, axis=1)  # (K,G)，逐粒子 k_j(x,x)。
    sigma_m, sigma_k = gm.std(axis=0), gv.std(axis=0)  # 超后验对均值/核对角的分歧，量纲不同。
    within_std = np.sqrt(gv.mean(axis=0))
    total_std = np.sqrt(gv.mean(axis=0) + gm.var(axis=0))
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    train_x = np.asarray(dataset["train"]["x"]).reshape(-1, 2)
    density, _, _ = np.histogram2d(train_x[:, 0], train_x[:, 1], bins=(theta, rate))
    centers_x, centers_y = (theta[:-1] + theta[1:]) / 2, (rate[:-1] + rate[1:]) / 2
    support = density.T > 0
    for ax, values, title in zip(
        axes.ravel(),
        [sigma_m, sigma_k, within_std, total_std],
        [
            r"Hyperposterior disagreement: Std_j[m_j(x)]",
            r"Hyperposterior disagreement: Std_j[k_j(x,x)]",
            r"Within-GP scale: sqrt(E_j[k_j(x,x)])",
            r"Total latent scale: sqrt(E_j[k_j]+Var_j[m_j])",
        ],
    ):
        im = ax.pcolormesh(xx, yy, values.reshape(xx.shape), shading="auto", cmap="viridis")
        fig.colorbar(im, ax=ax)
        if support.any() and not support.all():
            ax.contour(
                centers_x,
                centers_y,
                support.astype(float),
                levels=[0.5],
                colors="white",
                linewidths=0.6,
            )
        ax.plot(x_np[:, 0], x_np[:, 1], "r-", lw=0.8)
        ax.set(title=title, xlabel="theta (deg)", ylabel="p (deg/s)")
    fig.suptitle("3. State-plane uncertainty (white: occupied training bins; red: test path)")
    figures["03_epistemic_state_plane"] = fig

    # 4. 先逐粒子条件化，再等权混合；使用混合 CDF 的 2.5/97.5% 分位数。
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    quantiles = {}
    for ax, result, name in zip(axes, [prior, posterior], ["Prior", "Conditioned"]):
        mu = result["particle_means"][:, i, :, 0]
        var = result["particle_variances"][:, i, :, 0]
        band = mixture_quantiles(mu, var)
        quantiles[name] = band
        np.testing.assert_allclose(mu.mean(axis=0), result["mean"][i, :, 0], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(
            var.mean(axis=0) + mu.var(axis=0), result["latent_var"][i, :, 0], rtol=1e-6, atol=1e-7
        )
        for j in range(k):
            ax.plot(t, mu[j], color=colors[j], alpha=0.5, lw=0.8)
        ax.fill_between(
            t, *band, color="tab:blue", alpha=0.20, label="Mixture pointwise 95% interval"
        )
        ax.plot(t, mu.mean(axis=0), color="tab:blue", lw=2, label="Equal-weight mixture mean")
        ax.plot(t, result["truth"][i, :, 0], "k--", lw=1.5, label="True task function")
        ax.axvspan(cfg.identify_start, cfg.identify_end, color="gray", alpha=0.12)
        if name == "Conditioned":
            mask = posterior["context_mask"]
            ax.scatter(
                t[mask],
                posterior["observations"][i, mask, 0],
                s=9,
                color="tab:orange",
                label="Context observations",
            )
        ax.set_title(f"{name}: {k} equally weighted Gaussian components")
        _style(ax, ylabel="Function value")
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("4. Combine particle predictions (latent function; observation noise excluded)")
    figures["04_mixture_prediction"] = fig

    # 5. 理论先验 vs 完整混合先验：均值 (N,)，方差 (N,)，均为物理单位。
    # v_mix=E_j[k_j(x,x)]+Var_j[m_j(x)]，与图2的直接平均核对角不同。
    # 不含观测噪声、不使用识别数据；理论方差沿用数据生成模型的两组参数扰动。
    mixture_variance = variance_average + means.var(axis=0, ddof=0)
    theoretical_variance = np.diag(cov_theory)
    np.testing.assert_allclose(mixture_variance, prior["latent_var"][i, :, 0], rtol=1e-6, atol=1e-7)
    # 阴影使用标准差而不是方差，保证与均值同量纲；两者均画 ±1σ。
    theoretical_std = np.sqrt(np.maximum(theoretical_variance, 0.0))
    mixture_std = np.sqrt(np.maximum(mixture_variance, 0.0))
    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    ax.fill_between(
        t, nominal - theoretical_std, nominal + theoretical_std,
        color="tab:orange", alpha=0.22, linewidth=0,
        label="Theoretical mean +/- 1 std",
    )
    ax.fill_between(
        t, mean_average - mixture_std, mean_average + mixture_std,
        color="tab:blue", alpha=0.22, linewidth=0,
        label="Mixture mean +/- 1 std",
    )
    ax.plot(t, nominal, color="tab:orange", linestyle="--", lw=2, label="Theoretical mean")
    ax.plot(t, mean_average, color="tab:blue", lw=2, label="Mixture mean")
    ax.set_title(f"Theory vs mixture prior | {k} particles | test trajectory {i}")
    _style(ax, ylabel="Function value")
    ax.legend(fontsize=9)
    figures["05_theory_vs_mixture_moments"] = fig

    # 保存可复查数据和数值对比，不修改 checkpoint 与已保存的 predict/epistemic 结果。
    heldout = ~posterior["context_mask"]
    error = posterior["mean"][i, heldout, 0] - posterior["truth"][i, heldout, 0]
    bound = quantiles["Conditioned"][:, heldout]
    truth = posterior["truth"][i, heldout, 0]
    metrics = dict(
        trajectory_id=int(i),
        particles=int(k),
        weights=[1 / k] * k,
        nominal_mean_rmse=float(np.sqrt(np.mean((mean_average - nominal) ** 2))),
        nominal_kernel_diagonal_rmse=float(
            np.sqrt(np.mean((variance_average - np.diag(cov_theory)) ** 2))
        ),
        nominal_kernel_relative_frobenius_error=float(
            np.linalg.norm(diff) / max(np.linalg.norm(cov_theory), 1e-12)
        ),
        mean_kernel_diagonal=float(variance_average.mean()),
        mean_theoretical_kernel_diagonal=float(np.diag(cov_theory).mean()),
        selected_heldout_rmse=float(np.sqrt(np.mean(error**2))),
        selected_pointwise_95_coverage=float(np.mean((truth >= bound[0]) & (truth <= bound[1]))),
        all_test_heldout_rmse=float(posterior["metrics"]["rmse"]),
        grid_theta_bounds=[-4, 4],
        grid_rate_bounds=[-10, 10],
        grid_mean_disagreement_range=[float(sigma_m.min()), float(sigma_m.max())],
        grid_kernel_diagonal_disagreement_range=[float(sigma_k.min()), float(sigma_k.max())],
        mean_disagreement_peak=points[np.argmax(sigma_m)].tolist(),
        kernel_disagreement_peak=points[np.argmax(sigma_k)].tolist(),
        kernel_average_definition="E_j[phi_j P_j phi_j^T], excludes Cov_j[m_j]",
        mixture_definition="1/K sum_j Normal(mu_j, v_j); fixed equal weights after conditioning",
        phi_definition="raw phi at normalized inputs; P includes y_scale squared",
        interval_definition="pointwise quantiles of latent Gaussian mixture, not a simultaneous band",
        covariance_reference="WingRock two grouped multipliers, std_a from saved model config",
    )
    for values in [means, phis, matrices, kernels, gm, gv]:
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite diagnostic output")
    np.savez_compressed(
        output / "particle_analysis_data.npz",
        t=t,
        x=x_np,
        m=means,
        phi=phis,
        P=matrices,
        F=features,
        mean_average=mean_average,
        mixture_variance=mixture_variance,
        theoretical_variance=theoretical_variance,
        kernel_average=kernel_average,
        nominal_mean=nominal,
        nominal_kernel=cov_theory,
        grid_points=points,
        grid_m=gm,
        grid_kdiag=gv,
        prior_quantiles=quantiles["Prior"],
        posterior_quantiles=quantiles["Conditioned"],
    )
    (output / "analysis_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    res.save_named_figures(figures, output, dpi=300)
    (output / "plot_metadata.json").write_text(
        json.dumps(dict(figures=list(figures), trajectory_id=int(i), particles=int(k)), indent=2),
        encoding="utf-8",
    )
    for fig in figures.values():
        plt.close(fig)

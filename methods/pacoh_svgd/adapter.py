"""接入 common.runner；计时包括 GPU 同步，不混入绘图时间。"""

import argparse
import json
import pickle
import time
from pathlib import Path
import numpy as np
import torch
from methods.full_bayesian.main import build_args
from .spectral import add_spectral_args
from .model import PACOH, svgd_direction


def build_config(argv=None):
    parser = argparse.ArgumentParser()
    add_spectral_args(parser)
    cfg = build_args([])
    vars(cfg).update(vars(parser.parse_args([] if argv is None else argv)))
    cfg.task_objective = "posterior_expected_nll"
    cfg.n_particles = 5
    cfg.svgd_lr = 1e-3
    cfg.train_samples = 100
    cfg.test_samples = 30
    cfg.x_lim = 1.0
    cfg.isRandX = True
    cfg.context_points = 10
    cfg.eval_batch_size = 5
    return cfg


def synchronize(cfg):
    if str(cfg.device).startswith("cuda"):
        torch.cuda.synchronize()


def load_data(cfg):
    with open(cfg.dataset_path, "rb") as stream:
        return pickle.load(stream)


def tensor(x, cfg):
    return torch.as_tensor(x, device=cfg.device, dtype=torch.float32)


def train(cfg):
    synchronize(cfg)
    start = time.perf_counter()
    data = load_data(cfg)["train"]
    x, y = tensor(data["x"], cfg), tensor(data["yn"], cfg)
    model = PACOH(cfg)
    model.normalize_from(x, y)
    # Adam 只对 SVGD 方向做步长预条件，不对 log_target 直接做 MAP 优化。
    optimizer = model.make_optimizer(lr=cfg.svgd_lr)
    history = []
    loss_key = {
        "posterior_expected_nll": "posterior_expected_nll_per_point",
        "marginal_likelihood": "negative_log_marginal_per_point",
    }[cfg.task_objective]
    synchronize(cfg)
    training_start = time.perf_counter()
    for step in range(cfg.n_iters):

        # minibatch 按任务/轨迹抽样：B=min(batch_size,n_tasks)，每条轨迹保留全部 m 个点。
        # batch_size 在实验 JSON 的 parameters 中设置；WingRock 使用 pacoh_wingrock.json。
        ids = torch.randperm(len(x), device=x.device)[: cfg.batch_size]  # (B,)
        # x[ids]:(B,m,dx)，y[ids]:(B,m,1)；log_target 内用 n_tasks/B 修正任务和。

        target, task_log_score = model.log_target(x[ids], y[ids], len(x))
        score = torch.autograd.grad(target.sum(), model.particles)[0]
        direction, h = svgd_direction(model.particles, score)

        if not torch.isfinite(direction).all():
            raise FloatingPointError(f"Non-finite SVGD direction at {step}")

        optimizer.zero_grad(set_to_none=True)
        model.particles.grad = -direction.detach()
        optimizer.step()

        if step % cfg.print_every == 0 or step == cfg.n_iters - 1:
            synchronize(cfg)
            row = dict(
                step=step + 1,
                negative_log_target=float(-target.detach().mean()),
                bandwidth=float(h),
                elapsed_seconds=time.perf_counter() - training_start,
            )
            row[loss_key] = float(-task_log_score.detach().mean() / x.shape[1])
            history.append(row)
            print(json.dumps(row), flush=True)

    synchronize(cfg)
    training_seconds = time.perf_counter() - training_start

    torch.save(dict(state=model.state_dict(), cfg=vars(cfg), history=history), cfg.log_path)
    timing = dict(
        train_seconds=training_seconds,
        train_with_setup_and_save_seconds=time.perf_counter() - start,
        device=cfg.device,
        n_tasks=len(x),
        points_per_task=x.shape[1],
        particles=cfg.n_particles,
        iterations=cfg.n_iters,
        task_objective=cfg.task_objective,
        hyperprior_mean=0.0,
        hyperprior_std=model.hyper_std,
        lambda_=len(x),
        beta=x.shape[1],
        score_coefficient=1 / (x.shape[1] + 1),
    )
    Path(cfg.log_path).with_name("training_metrics.json").write_text(
        json.dumps(timing, indent=2), encoding="utf-8"
    )
    return model


def predictor(cfg):
    saved = torch.load(cfg.log_path, map_location=cfg.device, weights_only=False)
    from types import SimpleNamespace

    model_cfg = SimpleNamespace(**saved["cfg"])
    model_cfg.device = cfg.device
    model = PACOH(model_cfg)
    model.load_state_dict(saved["state"])
    return model.eval()


def evaluate(cfg, adapt):
    synchronize(cfg)
    start = time.perf_counter()
    model = predictor(cfg)
    data = load_data(cfg)["test"]
    x, y, yn = (tensor(data[k], cfg) for k in ("x", "y", "yn"))
    results = []
    # wingrock 使用当前实验的 [0,1) 秒识别段；三次函数用前 10 点。
    if x.shape[-1] == 2:
        t = torch.as_tensor(data["t"][0], device=x.device)
        mask = (t >= cfg.identify_start) & (t < cfg.identify_end)
    else:
        mask = torch.arange(x.shape[1], device=x.device) < cfg.context_points
    if adapt and (not mask.any() or mask.all()):
        raise ValueError("Context must leave held-out test points")
    for begin in range(0, len(x), cfg.eval_batch_size):
        xx = x[begin : begin + cfg.eval_batch_size]
        yy = yn[begin : begin + cfg.eval_batch_size]
        r = model.predict(xx, xx[:, mask] if adapt else None, yy[:, mask] if adapt else None)
        results.append({k: v.detach().cpu().numpy() for k, v in r.items()})
    result = {
        k: np.concatenate([r[k] for r in results], axis=1 if k.startswith("particle_") else 0)
        for k in results[0]
    }
    # 指标只计算未参与识别的点；NLPD 采用粒子高斯混合，不用矩匹配正态。
    selected = (~mask).cpu().numpy() if adapt else np.ones(x.shape[1], dtype=bool)
    target = y.cpu().numpy()[:, selected]
    observed = yn.cpu().numpy()[:, selected]
    mean = result["mean"][:, selected]
    means = torch.as_tensor(result["particle_means"][:, :, selected])
    noise = float(model.noise * model.y_scale[0])
    obsvar = torch.as_tensor(result["particle_variances"][:, :, selected]) + noise**2
    logp = -0.5 * (
        torch.log(2 * torch.pi * obsvar) + (torch.as_tensor(observed) - means).square() / obsvar
    )
    nlpd = -(torch.logsumexp(logp, dim=0) - np.log(means.shape[0])).mean().item()
    synchronize(cfg)
    metrics = dict(
        rmse=float(np.sqrt(np.mean((mean - target) ** 2))),
        mixture_nlpd=nlpd,
        evaluation_seconds=time.perf_counter() - start,
        context_points=int(mask.sum()) if adapt else 0,
        test_tasks=len(x),
        held_out_points_per_task=int(selected.sum()),
    )
    result.update(
        x=x.cpu().numpy(),
        truth=y.cpu().numpy(),
        observations=yn.cpu().numpy(),
        context_mask=mask.cpu().numpy(),
        metrics=metrics,
    )
    name = "predict" if adapt else "epistemic"
    Path(cfg.log_path).with_name(name + "_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return result


@torch.no_grad()
def predict(cfg):
    return evaluate(cfg, True)


@torch.no_grad()
def epistemic(cfg):
    return evaluate(cfg, False)


def plot(cfg):
    import matplotlib.pyplot as plt

    saved = torch.load(cfg.log_path, map_location="cpu", weights_only=False)
    history = saved["history"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    loss_key = (
        "posterior_expected_nll_per_point"
        if "posterior_expected_nll_per_point" in history[0]
        else "negative_log_marginal_per_point"
    )
    for ax, key in zip(axes, ["negative_log_target", loss_key]):
        ax.plot([r["step"] for r in history], [r[key] for r in history])
        ax.set(xlabel="Iteration", ylabel=key)
        ax.set_yscale("symlog")
    fig.tight_layout()
    fig.savefig(Path(cfg.pics_path) / "training.png", dpi=160)
    plt.close(fig)
    if cfg.dx == 2 and all(
        Path(cfg.log_path).with_name(name + ".pkl").exists() for name in ("predict", "epistemic")
    ):
        # WingRock 复用原全贝叶斯绘图样式，图片仍保存到当前实验的 cfg.pics_path。
        from .plotting import plot_wingrock

        return plot_wingrock(cfg)

    for name in ("predict", "epistemic"):
        path = Path(cfg.log_path).with_name(name + ".pkl")
        if not path.exists():
            continue
        with path.open("rb") as stream:
            r = pickle.load(stream)
        i = min(cfg.trajectory_id, len(r["mean"]) - 1)
        axis = r["x"][i, :, 0] if cfg.dx == 1 else np.arange(len(r["mean"][i])) * cfg.dt
        fig, ax = plt.subplots(figsize=(9, 4))
        mean = r["mean"][i, :, 0]
        std = np.sqrt(r["latent_var"][i, :, 0])
        ax.plot(axis, r["truth"][i, :, 0], label="True function")
        ax.plot(axis, mean, label="Mixture mean")
        ax.fill_between(
            axis,
            mean - 1.96 * std,
            mean + 1.96 * std,
            alpha=0.25,
            label="Latent +/- 1.96 std (moment band)",
        )
        if name == "predict":
            mask = r["context_mask"]
            ax.scatter(axis[mask], r["observations"][i, mask, 0], s=12, label="Context")
        ax.set(
            xlabel="x" if cfg.dx == 1 else "Time (s)",
            ylabel="y",
            title="PACOH low-rank GP: " + name,
        )
        ax.legend()
        fig.tight_layout()
        fig.savefig(Path(cfg.pics_path) / (name + ".png"), dpi=160)

        if name == "epistemic":
            # 超后验的均值函数和方差函数均带认知不确定性；分别展示粒子差异。
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            for particle in range(len(r["particle_means"])):
                axes[0].plot(axis, r["particle_means"][particle, i, :, 0], alpha=0.6)
                axes[1].plot(axis, r["particle_variances"][particle, i, :, 0], alpha=0.6)
            axes[0].set(
                title="Prior mean functions across particles",
                xlabel="x" if cfg.dx == 1 else "Time (s)",
            )
            axes[1].set(
                title="Prior variance functions across particles",
                xlabel="x" if cfg.dx == 1 else "Time (s)",
            )
            fig.tight_layout()
            fig.savefig(Path(cfg.pics_path) / "prior_particles.png", dpi=160)

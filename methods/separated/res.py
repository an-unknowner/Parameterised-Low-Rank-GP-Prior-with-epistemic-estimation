import numpy as np
import torch
import copy
from scipy.linalg import block_diag
import matplotlib
import matplotlib.pyplot as plt
from methods.separated import utils
from common.gp_prior_learn.utils import Torch2Np


# region dataset plot
def plot_trajectory_and_dynamics(log):
    t = log["t"]

    fig = plt.figure(figsize=(12, 10))

    # 1) 控制输入与实际舵偏
    plt.subplot(3, 1, 1)
    plt.plot(t[0, :], log["delta_cmd"][0, :], label="delta_cmd")
    plt.plot(t[0, :], log["v"][0, :], label="v (actual deflection)")
    plt.xlabel("Time (s)")
    plt.ylabel("Input")
    plt.title("Control command and actuator state")
    plt.grid(True)
    plt.legend()

    # 2) 状态轨迹
    plt.subplot(3, 1, 2)
    plt.plot(t[0, :], log["theta"][0, :], label="theta")
    plt.plot(t[0, :], log["p"][0, :], label="p")
    plt.xlabel("Time (s)")
    plt.ylabel("State")
    plt.title("State trajectories")
    plt.grid(True)
    plt.legend()

    # 3) 角加速度组成项
    plt.subplot(3, 1, 3)
    plt.plot(t[0, :], log["Delta"][0, :], label="Delta")
    plt.xlabel("Time (s)")
    plt.ylabel("Dynamics term")
    plt.title(r"Dynamics decomposition: $\dot p = L v + \Delta$")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    return fig


def plot_basis_functions(log):
    t = log["t"]

    fig = plt.figure(figsize=(12, 10))

    plt.subplot(3, 2, 1)
    plt.plot(t[0, :], log["Phi"][0, :, 0])
    plt.title("phi0 = 1")
    plt.grid(True)

    plt.subplot(3, 2, 2)
    plt.plot(t[0, :], log["Phi"][0, :, 1])
    plt.title("phi1 = theta")
    plt.grid(True)

    plt.subplot(3, 2, 3)
    plt.plot(t[0, :], log["Phi"][0, :, 2])
    plt.title("phi2 = p")
    plt.grid(True)

    plt.subplot(3, 2, 4)
    plt.plot(t[0, :], log["Phi"][0, :, 3])
    plt.title("phi3 = |theta| * p")
    plt.grid(True)

    plt.subplot(3, 2, 5)
    plt.plot(t[0, :], log["Phi"][0, :, 4])
    plt.title("phi4 = |p| * p")
    plt.grid(True)

    plt.subplot(3, 2, 6)
    plt.plot(t[0, :], log["Phi"][0, :, 5])
    plt.title("phi5 = theta^3")
    plt.grid(True)

    plt.tight_layout()

    return fig


def plot_dataset_io(log, use_noisy=False, title="Dataset"):
    """
    绘制整个数据集的输入输出关系

    参数
    ----
    log : dict
        包含 x, y, yn 的数据集
    use_noisy : bool
        是否使用 yn（带噪）
    """

    # ===== 取数据 =====
    x = log["x"]  # (N,n,2)
    y = log["yn"] if use_noisy else log["y"]
    t = log["t"]

    # ===== 转 numpy =====
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    if isinstance(y, torch.Tensor):
        y = y.detach().cpu().numpy()
    if isinstance(t, torch.Tensor):
        t = t.detach().cpu().numpy()

    # ===== reshape =====
    x_sc = x.reshape(-1, x.shape[-1])  # (N*n, 2)
    y_sc = y.reshape(-1, y.shape[-1])  # (N*n, 1)

    theta = x_sc[:, 0]
    p = x_sc[:, 1]
    Delta = y_sc[:, 0]
    # ===== 作图 =====
    fig1 = plt.figure(figsize=(15, 4))

    # ===== 1. θ -> Δ =====
    plt.subplot(1, 3, 1)
    plt.scatter(theta, Delta, s=5, alpha=0.5)
    plt.xlabel("theta")
    plt.ylabel("Delta")
    plt.title(f"{title}: θ vs Δ")
    plt.grid(True)

    # ===== 2. p -> Δ =====
    plt.subplot(1, 3, 2)
    plt.scatter(p, Delta, s=5, alpha=0.5)
    plt.xlabel("p")
    plt.ylabel("Delta")
    plt.title(f"{title}: p vs Δ")
    plt.grid(True)

    # ===== 3. (θ,p) -> Δ =====
    plt.subplot(1, 3, 3)
    sc = plt.scatter(theta, p, c=Delta, s=5, cmap="viridis")
    plt.xlabel("theta")
    plt.ylabel("p")
    plt.title(f"{title}: Δ field")
    plt.grid(True)
    plt.colorbar(sc)

    plt.tight_layout()

    theta = log["theta"]
    p = log["p"]
    y = log["yn"] if use_noisy else log["y"]
    y = y.squeeze(-1)
    fig2 = plt.figure(figsize=(15, 4))

    # ===== 1. θ 随时间（不同轨迹）=====
    plt.subplot(1, 3, 1)
    for i in range(t.shape[0]):
        plt.plot(t[i], theta[i], alpha=0.3)
    plt.xlabel("time index")
    plt.ylabel("theta")
    plt.title("theta trajectories")
    plt.grid(True)

    # ===== 2. p 随时间（不同轨迹）=====
    plt.subplot(1, 3, 2)
    for i in range(t.shape[0]):
        plt.plot(t[i], p[i], alpha=0.3)
    plt.xlabel("time index")
    plt.ylabel("p")
    plt.title("p trajectories")
    plt.grid(True)

    # ===== 3. y(Delta) 随时间（不同轨迹）=====
    plt.subplot(1, 3, 3)
    for i in range(t.shape[0]):
        plt.plot(t[i], y[i], alpha=0.3)
    plt.xlabel("time index")
    plt.ylabel("Delta")
    plt.title("Delta trajectories")
    plt.grid(True)

    plt.tight_layout()
    return fig1, fig2


def plot_cov_theory(sys, std_a, x, title="Theoretical Covariance", cmap="viridis"):
    """
    计算并绘制给定数据上的理论协方差矩阵

    参数
    ----
    fun : callable
        基函数映射，输入 x，输出 phi
        要求输出形状为 (N, m) 或 (m, N)
    para_uncertain : array-like, shape (m, m)
        参数协方差矩阵
    x : array-like, shape (N,) 或 (N, d)
        输入数据
    title : str
        图标题
    cmap : str
        热力图颜色映射

    返回
    ----
    cov_th : ndarray, shape (N, N)
        理论协方差矩阵
    """

    cov_th = cal_cov_theory(sys, std_a, x)

    # ===== 画图 =====
    fig = plt.figure(figsize=(6, 5))

    plt.imshow(cov_th, origin="lower", aspect="auto", cmap=cmap)
    plt.xlabel("sample index")
    plt.ylabel("sample index")

    plt.title(title)
    plt.colorbar(label="Covariance")
    plt.tight_layout()

    return fig


def cal_cov_theory(sys, std_a, x):
    # ===== 转 numpy =====
    x = np.asarray(x)

    stds_a = [std_a, std_a]
    blocks = [v * v * np.ones((3, 3)) for v in stds_a]
    para_uncertain = block_diag(*blocks)

    # ===== 处理 x 维度 =====
    # 若 x 是一维数据点序列，转成 (N,1) 便于 fun 使用
    if x.ndim == 1:
        x_in = x[:, None]
    else:
        x_in = x

    # ===== 计算 phi =====
    sys.reset_W()
    phi = sys.phi(x_in)
    phi = np.asarray(phi) * sys.W.T

    # ===== 理论协方差 =====
    cov_th = phi @ para_uncertain @ phi.T  # (N,N)

    return cov_th


# endregion


# region train_res plot
@torch.no_grad()
def result_plot(args):

    log = utils.load_pickle(file_name=args.log_path)  # log记录训练结果和数据
    data = utils.load_pickle(file_name=args.dataset_path)  # data记录实验生成数据
    model = log["model"]
    sys = data["sys"]

    train_data = attach_prediction_to_log(model, data["train"])
    test_data = attach_prediction_to_log(model, data["test"])

    fig_train = plot_mean_var_compare(train_data, sys, args.std_a, title="train dataset")
    fig_test = plot_mean_var_compare(test_data, sys, args.std_a, title="test dataset")
    fig_loss = loss_show(log)
    fig_cov_learn, fig_cov_diff, fig_cov_th = plot_cov_learn(
        model, sys, args.std_a, train_data["x"]
    )

    fig_train.savefig(args.pics_path + "train_loss.png")
    fig_test.savefig(args.pics_path + "test_loss.png")
    fig_loss.savefig(args.pics_path + "loss.png")
    fig_cov_learn.savefig(args.pics_path + "cov_learn.png")
    fig_cov_diff.savefig(args.pics_path + "cov_diff.png")
    fig_cov_th.savefig(args.pics_path + "cov_th.png")


def plot_mean_var_compare(data, sys, std_a, title="Dataset", ci_scale=1.96):
    """
    从单个 log 中画：
    1. 学到的模型均值置信区间 ± ci_scale*std
    2. 真实值均值置信区间 ± ci_scale*std
    对比图

    要求 log 中至少包含：
        y          : 真实无噪值, shape (N,n,1) 或 (n,1)
        pred_mean  : 模型预测均值, shape (N,n,1) 或 (n,1)
        pred_std   : 模型预测标准差, shape (N,n,1) 或 (n,1)

    可选：
        t          : 时间, shape (N,n) 或 (n,)
    """
    required_keys = ["y", "pred_mean", "pred_std"]
    for k in required_keys:
        if k not in data:
            raise KeyError(
                f"Missing key '{k}' in log. Please save model predictions into log first."
            )

    y = np.asarray(data["y"])
    x = np.asarray(data["x"])[0]
    pred_mean = utils.ensure_3d(data["pred_mean"])  # (B, N, 1)
    pred_std = utils.ensure_3d(data["pred_std"])  # (B, N, 1)

    B, N, _ = y.shape

    if "t" in data:
        t = utils.ensure_2d(data["t"])  # (B, N)
        x_axis = t.mean(axis=0)
        x_label = "Time"
    else:
        x_axis = np.arange(N)
        x_label = "Sample index"

    # 对多条轨迹取统计均值和标准差
    sys.reset_W()
    y_mean = sys.uncertainty(x)[0].reshape(
        -1,
    )
    y_cov = cal_cov_theory(sys, std_a, x)
    y_std = np.sqrt(np.diag(y_cov))

    pred_mean = pred_mean.squeeze(0).squeeze(-1)
    pred_std = pred_std.squeeze(0).squeeze(-1)

    # 计算均值误差衡量
    diff = pred_mean - y_mean
    mse = np.mean(diff**2)
    mae = np.mean(np.abs(diff))

    fig = plt.figure(figsize=(10, 5))

    # 真实值均值和置信区间
    plt.plot(x_axis, y_mean, label="True mean")
    plt.fill_between(
        x_axis,
        y_mean - ci_scale * y_std,
        y_mean + ci_scale * y_std,
        alpha=0.25,
        label=f"True mean ± {ci_scale} std",
    )

    # 学习模型均值和置信区间
    plt.plot(x_axis, pred_mean, label="Predicted mean")
    plt.fill_between(
        x_axis,
        pred_mean - ci_scale * pred_std,
        pred_mean + ci_scale * pred_std,
        alpha=0.25,
        label=f"Predicted mean ± {ci_scale} std",
    )

    # 在图中显示 MSE / MAE
    metrics_text = f"MSE = {mse:.4e}\nMAE = {mae:.4e}"
    plt.text(
        0.02,
        0.98,
        metrics_text,
        transform=plt.gca().transAxes,
        verticalalignment="top",
        bbox=dict(boxstyle="round", alpha=0.2),
    )

    plt.xlabel(x_label)
    plt.ylabel("Delta")
    plt.title(f"{title}: mean and uncertainty comparison")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    return fig


@torch.no_grad()
def attach_prediction_to_log(model, data):
    """
    给 log 添加:
        pred_mean
        pred_std

    需要 log 里有 x
    取其中的第一组数据
    """
    if "x" not in data:
        raise KeyError("Missing key 'x' in log.")

    new_log = copy.deepcopy(data)

    x = data["x"]
    device = next(model.parameters()).device

    # ===== 转 tensor =====
    if not isinstance(x, torch.Tensor):
        x_tensor = torch.as_tensor(x, dtype=torch.float32, device=device)
    else:
        x_tensor = x.to(device=device, dtype=torch.float32)

    # ===== 处理维度 =====
    if x_tensor.ndim == 3:
        # (N, n, dx) → 取第一组
        x_tensor = x_tensor[0]

    elif x_tensor.ndim == 2:
        # (n, dx) → 保持
        pass

    elif x_tensor.ndim == 1:
        # (n,) → (n,1)
        x_tensor = x_tensor.unsqueeze(-1)

    else:
        raise ValueError(f"Unsupported shape: {tuple(x_tensor.shape)}")

    model.eval()

    K = model.ker(x_tensor)  # mean: (N,n,1), K: (N,n,n,dy?) 或类似
    pred_mean = model.mean(x_tensor)

    if K.dim() == 2:
        pred_var = torch.diagonal(K, dim1=-2, dim2=-1).unsqueeze(-1)
    else:
        raise ValueError(f"Unsupported K shape: {K.shape}")

    pred_std = torch.sqrt(torch.clamp(pred_var, min=1e-12))

    new_log["pred_mean"] = utils.Torch2Np(pred_mean)
    new_log["pred_std"] = utils.Torch2Np(pred_std)

    return new_log


def loss_show(log, title="Training Loss", save_path=None):
    """
    从 log 字典中读取 losses 并画图

    参数
    ----
    log : dict
        包含 'losses' 字段的日志字典
    title : str
        图标题
    save_path : str or None
        若不为 None，则保存图片到该路径
    show : bool
        是否显示图片

    返回
    ----
    fig : matplotlib.figure.Figure
    ax  : matplotlib.axes.Axes
    """
    if "losses" not in log:
        raise KeyError("log does not contain key 'losses'")

    losses = np.asarray(log["losses"], dtype=np.float64)
    # losses = np.log(losses)

    if losses.ndim != 1:
        losses = losses.reshape(-1)

    if losses.size == 0:
        raise ValueError("log['losses'] is empty")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(len(losses)), losses, label="train loss")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.grid(True)
    ax.legend()

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


@torch.no_grad()
def plot_cov_learn(model, sys, std_a, x, title="Kernel Covariance"):
    """
    绘制协方差矩阵 K 的热力图

    参数
    ----
    model : PriorLearn
    x     : (n, dx) 或 (N, n, dx)
    """
    # ===============计算预测协方差矩阵====================
    device = next(model.parameters()).device

    # ===== 转 tensor =====
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x, dtype=torch.float32, device=device)
    else:
        x = x.to(device=device, dtype=torch.float32)

    # ===== 维度处理 =====
    if x.ndim == 2:
        x = x.unsqueeze(0)  # (1,n,dx)

    elif x.ndim == 3:
        x = x[0:1]  # 只取一条轨迹 (1,n,dx)

    else:
        raise ValueError(f"Unsupported shape: {x.shape}")

    # ===== 调用 kernel =====
    K = model.ker(x)  # 可能返回 (K, mean) 或 K

    # 兼容两种情况
    if isinstance(K, tuple):
        K = K[0]

    # ===== 转 numpy =====
    if K.ndim == 3:
        K = K[0]  # (n,n)

    K = K.detach().cpu().numpy()
    # ===== 计算理论协方差矩阵 =====
    x_np = Torch2Np(x)[0]
    y_cov = cal_cov_theory(sys, std_a, x_np)

    # ===== 作图 =====
    fig1 = plt.figure(figsize=(6, 5))

    plt.imshow(K, origin="lower", cmap="viridis", aspect="auto")
    plt.colorbar(label="Covariance")
    plt.xlabel("Index")
    plt.ylabel("Index")
    plt.title(title)
    plt.tight_layout()

    fig2 = plt.figure(figsize=(6, 5))

    norm = matplotlib.colors.TwoSlopeNorm(vcenter=0.0)
    plt.imshow(y_cov - K, origin="lower", cmap="RdBu_r", aspect="auto", norm=norm)
    plt.colorbar(label="Covariance diff")
    plt.xlabel("Index")
    plt.ylabel("Index")
    plt.title(title + " diff")
    plt.tight_layout()

    fig3 = plt.figure(figsize=(6, 5))

    norm = matplotlib.colors.TwoSlopeNorm(vcenter=0.0)
    plt.imshow(y_cov, origin="lower", cmap="viridis", aspect="auto", norm=norm)
    plt.colorbar(label="Covariance theory")
    plt.xlabel("Index")
    plt.ylabel("Index")
    plt.title(title + " theory")
    plt.tight_layout()

    return fig1, fig2, fig3


def plot_traj_identify(log_pre, title="Trajectory identification", sigma_scale=1.96):
    """
    展示轨迹预测结果

    参数
    ----
    log_pre : dict
        traj_identify 返回的字典，包含:
            x, y, yn, t, y_pre, y_std, theta, theta_cov
    title : str
        图标题
    sigma_scale : float
        标准差带倍数，默认画 ±2σ
    """

    t = np.asarray(log_pre["t"])
    y_nominal = np.asarray(log_pre["y_nominal"])
    y = np.asarray(log_pre["y"])
    yn = np.asarray(log_pre["yn"])

    t_pred = np.asarray(log_pre["t_pred"])
    t0 = t_pred.min()
    y_pre = np.asarray(log_pre["y_pre"])
    y_std = np.asarray(log_pre["y_std"])

    idx = np.searchsorted(t, t_pred)
    y_tr = y[idx]

    diff = y_pre - y_tr
    mse = np.mean(diff**2)
    mae = np.mean(np.abs(diff))

    fig = plt.figure(figsize=(8, 4.5))

    y_up = y_pre + sigma_scale * y_std
    y_low = y_pre - sigma_scale * y_std

    plt.plot(t, y, color="black", linewidth=2, label="true")
    plt.plot(t, yn, color="gray", linestyle=":", label="measured")
    plt.plot(t_pred, y_nominal, color="blue", linestyle="--", linewidth=1.5, label="nominal")
    line = plt.plot(t_pred, y_pre, color="red", linewidth=2, label="predicted")

    plt.fill_between(
        t_pred,
        y_low,
        y_up,
        alpha=0.25,
        label=f"±{sigma_scale:.2f}σ",
        color=line[0].get_color(),
    )

    plt.axvline(t0, color="black", linestyle="--", linewidth=1)

    # 在图中显示 MSE / MAE
    metrics_text = f"MSE = {mse:.4e}\nMAE = {mae:.4e}"
    plt.text(
        0.02,
        0.98,
        metrics_text,
        transform=plt.gca().transAxes,
        verticalalignment="top",
        bbox=dict(boxstyle="round", alpha=0.2),
    )

    plt.xlabel("t")
    plt.ylabel("y")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    return fig


# endregion

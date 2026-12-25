"""PACOH-GP：复用现有 MLP/BfnKer，以 SVGD 从超先验直接训练。"""

import math
from methods.pacoh_svgd.spectral import spectral_limits
import torch
from torch import nn
from torch.func import functional_call, vmap
from common.gp_prior_learn.utils import MLP, loglik_mvn
from common.gp_prior_learn.ker_net import BayesianBfnKer as BfnKer


class LowRankPrior(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mean = MLP(di=cfg.dx, do=cfg.dy, activation=nn.GELU,
                        width=getattr(cfg, "prior_mlp_width", None),
                        layers=getattr(cfg, "prior_mlp_layers", 4))
        self.ker = BfnKer(cfg)

    def forward(self, x, covariance_shift=None):
        # 每个输入输出均值标量与 r 维核特征；批量维度由 ... 表示。
        mean = self.mean(x)  # (..., m, 1)：均值 mu(x)
        phi = self.ker.phi(x)  # (..., m, r)：原始特征 Phi(x)
        p0 = self.ker.P0  # (r, r)：对称正定协方差，可含非对角项
        if covariance_shift is not None:
            identity = torch.eye(p0.shape[-1], dtype=p0.dtype, device=p0.device)
            p0 = p0 + covariance_shift * identity
        factor = torch.linalg.cholesky(p0)  # (r, r)：下三角 L，满足 P0=L L^T
        features = phi @ factor  # (..., m, r)：F=Phi L；必须矩阵乘法，不能逐元素乘
        # F(x) F(x')^T = Phi(x) P0 Phi(x')^T，保留 P0 的全部相关性。
        # L 是协方差因子，不要求是对称矩阵平方根；这里使用 L，不是 L^T。
        return mean, features  # (..., m, 1)，(..., m, r)


def low_rank_log_prob(y, mean, features, noise):
    """论文 5.2 的批量 log Z_m = log p(y|X,phi)，返回 [粒子数,任务数]。

    beta=m 时，配分函数是积分掉任务函数的 GP 边缘似然（MLL）。
    这里仅计算 MLL；最大化 MLL 才叫边缘极大似然估计。PACOH 用其
    梯度加上超先验梯度构造超后验得分，再按公式 (7) 做 SVGD。

    直接复用原有 loglik_mvn 的 noise_diag 加速接口。features 已吸收
    P0 的 Cholesky 因子，因此 U=features、C=I（用 None 表示）。
    y: [B,m,1]；mean/features: [K,B,m,1/r]；结果: [K,B]。
    仅计算 r×r Cholesky，不构造 m×m 矩阵；双精度用于似然推断。
    """
    return loglik_mvn(
        y.double().squeeze(-1),
        mean.double().squeeze(-1),
        A=None,
        U=features.double(),
        C=None,
        noise_diag=noise.double().square().expand(y.shape[-2]),
        include_constant=True,
    )


def _weight_posterior(features, residual, noise_variance):
    # F: (..., N, r)，e=y-m: (..., N, 1)，G=F^T F/sigma²: (..., r, r)。
    ft = features.transpose(-1, -2)
    gram = (ft @ features) / noise_variance
    identity = torch.eye(features.shape[-1], device=features.device, dtype=features.dtype)
    chol = torch.linalg.cholesky(identity + gram)  # S=I+G=LL^T，后验协方差为 S^-1。
    rhs = (ft @ residual) / noise_variance  # (..., r, 1)
    weights = torch.cholesky_solve(rhs, chol)  # (..., r, 1)，白化权重的后验均值。
    return weights, chol, gram


def posterior_expected_nll(y, mean, features, noise):
    """截图中的逐任务平均负对数似然，输出 (K, B)。

    y: (B,N,1)，mean/F: (K,B,N,1/r)。对同一任务全部 N 个点求权重后验，
    再精确计算该后验下的期望，不采样。梯度通过后验均值和协方差传播。
    """
    f = features.double()
    variance = noise.double().square()
    residual = y.double() - mean.double()  # (K, B, N, 1)
    weights, chol, gram = _weight_posterior(f, residual, variance)
    fit = (residual - f @ weights).square().mean(dim=(-2, -1)) / variance  # (K,B)
    # sum_i Var(f_i z)/sigma² = tr(S^-1 G)，只使用 r×r 矩阵。
    spread = torch.cholesky_solve(gram, chol).diagonal(dim1=-2, dim2=-1).sum(-1) / f.shape[-2]
    return 0.5 * (math.log(2 * math.pi) + variance.log() + fit + spread)


def svgd_direction(
    particles, score
):  # 输入 particles/score: (K,d)；输出 direction: (K,d)，h: 标量 ()
    """公式 (7)：RBF 得分加权项 + 排斥项，最后对 K 个粒子取平均。

    K 为粒子数，d 为每个粒子的参数个数；score_i=grad_phi_i log Q(phi_i)。
    核 G_ij=exp(-||phi_j-phi_i||²/h)，这里 h 是指数分母，不是长度尺度。
    sum_j grad_phi_j G_ij = 2/h * (phi_i sum_j G_ij - sum_j G_ij phi_j)。

    h 每步按当前粒子距离更新；本次核梯度中将 h 视为常数（p 已 detach）。
    这是 median heuristic 的变体，不是 PAC-Bayes 目标推导出的最优带宽。
    原始 SVGD 论文第 5 节使用动态中位数；作者代码使用 log(K+1)：
    https://github.com/dilinwang820/Stein-Variational-Gradient-Descent/blob/master/python/svgd.py
    PACOH 作者实现也支持动态/固定带宽：
    https://github.com/jonasrothfuss/meta_learning_pacoh/blob/master/meta_learn/svgd.py
    本实现取严格上三角且 torch.median 偶数样本取较小中位数；
    PACOH 的 RBF 实现取包含对角线的整矩阵 NumPy 中位数，两者并非逐值相同。
    """
    p = particles.detach()  # (K,d)：粒子当前位置，断开核计算的自动求导图
    distance = torch.cdist(p, p).square()  # (K,K)：distance_ij=||phi_i-phi_j||²
    if len(p) < 2:  # len(p)=K：Python 整数；当前中位数策略要求 K>=2
        raise ValueError("SVGD requires at least two particles")  # 异常，无返回张量

    mask = torch.triu(
        torch.ones_like(distance, dtype=torch.bool), diagonal=1
    )  # (K,K)：布尔掩码，选 i<j
    h = (distance[mask].median() / math.log(len(p) + 1)).clamp_min(
        1e-8
    )  # distance[mask]: (K*(K-1)//2,)；median/h: 标量 ()

    kernel = torch.exp(-distance / h)  # (K,K)：G_ij；h 广播至全部粒子对
    repulsion = (2 / h) * (
        p * kernel.sum(1, keepdim=True) - kernel @ p
    )  # (K,d)：行和 (K,1)，广播乘积及 G@p 均为 (K,d)
    return (kernel @ score + repulsion) / len(p), h  # G@score/方向: (K,d)；除以标量 K；h: 标量 ()


class PACOH(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.dy != 1 or cfg.dropout != 0:
            raise ValueError("当前实现仅支持标量输出且 dropout=0")
        self.cfg = cfg
        self.register_buffer(
            "covariance_shift",
            torch.tensor(float(getattr(cfg, "pacoh_covariance_shift", 1.0)), device=cfg.device),
        )
        self.template = LowRankPrior(cfg).to(cfg.device)  # 低秩高斯模板
        self.layout = [
            (name, p.shape, p.numel()) for name, p in self.template.named_parameters()
        ]  # 模板网络参数设置
        # 与已有数据配置一致：wingrock softplus(-1.5)，cubic softplus(0)。
        # 对全部 GP 参数（包括 P0 的 softplus 原始参数）施加零均值高斯。
        self.hyper_std = torch.nn.functional.softplus(torch.tensor(cfg.prior_std_rho)).item()
        self.particles = nn.Parameter(
            torch.randn(cfg.n_particles, sum(n for _, _, n in self.layout), device=cfg.device)
            * self.hyper_std
        )
        initial_shift = float(getattr(cfg, "pacoh_initial_covariance_shift", 0.0))
        if initial_shift:
            self._shift_initial_covariance(initial_shift)

        # 数组，需要时根据模板填充数字

        self.template.requires_grad_(False)
        for name, size in [
            ("x_center", cfg.dx),
            ("x_scale", cfg.dx),
            ("y_center", 1),
            ("y_scale", 1),
        ]:
            self.register_buffer(
                name,
                (
                    torch.ones(size, device=cfg.device)
                    if "scale" in name
                    else torch.zeros(size, device=cfg.device)
                ),
            )
        self.register_buffer("noise", torch.as_tensor(cfg.stdM, device=cfg.device).reshape(()))

    @torch.no_grad()
    def _shift_initial_covariance(self, shift):
        # P is diagonal: P_ii = softplus(raw_i) + eps. Re-encode P + shift*I.
        offset = 0
        for name, _, size in self.layout:
            if name == "ker.P0_param.raw":
                raw = self.particles[:, offset : offset + size]
                diagonal = torch.nn.functional.softplus(raw) + shift
                raw.copy_(diagonal + torch.log(-torch.expm1(-diagonal)))
                return
            offset += size
        raise RuntimeError("PACOH initialization requires a diagonal covariance")

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ):
        key = prefix + "covariance_shift"
        if key not in state_dict:
            # Checkpoints predating the identity shift used the raw covariance.
            state_dict[key] = torch.zeros_like(self.covariance_shift)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    @torch.no_grad()
    def project_spectral_norm(self):
        limits = spectral_limits(self.cfg)
        if not limits:
            return
        # Batch small SVDs on CPU with one transfer per direction.
        values = self.particles.detach().cpu()
        offset = 0
        for name, shape, size in self.layout:
            limit = next((v for prefix, v in limits.items() if name.startswith(prefix)), None)
            if limit is not None and name.endswith(".weight") and len(shape) == 2:
                weights = values[:, offset:offset + size].view(-1, *shape)
                norms = torch.linalg.svdvals(weights.double())[:, 0]
                weights.div_((norms / limit).clamp_min(1)[:, None, None])
            offset += size
        if values.device != self.particles.device:
            self.particles.copy_(values)

    def make_optimizer(self, lr):
        self.project_spectral_norm()
        optimizer = torch.optim.Adam([self.particles], lr=lr)
        if spectral_limits(self.cfg):
            optimizer.register_step_post_hook(self._project_after_step)
        return optimizer

    def _project_after_step(self, optimizer, args, kwargs):
        self.project_spectral_norm()

    def normalize_from(self, x, y):
        # 仅用训练数据统计量，测试任务不参与归一化和超先验设置。
        if self.cfg.flag_normalize:
            self.x_center.copy_(x.mean((0, 1)))
            self.x_scale.copy_(x.std((0, 1)).clamp_min(1e-6))
            self.y_center.copy_(y.mean((0, 1)))
            self.y_scale.copy_(y.std((0, 1)).clamp_min(1e-6))
        self.noise.copy_(
            torch.as_tensor(self.cfg.stdM, device=x.device).reshape(()) / self.y_scale[0]
        )

    def outputs(self, x):
        params = {}
        offset = 0
        for name, shape, n in self.layout:
            params[name] = self.particles[:, offset : offset + n].reshape(
                self.cfg.n_particles, *shape
            )
            offset += n
        # 复用同一网络结构，vmap 同时评估全部粒子；无 Python 粒子循环。
        return vmap(
            lambda p: functional_call(self.template, p, (x, self.covariance_shift))
        )(params)

    def log_target(self, x, y, n_tasks):
        mean, f = self.outputs((x - self.x_center) / self.x_scale)
        yn = (y - self.y_center) / self.y_scale
        m = x.shape[1]
        # 旧存档没有 task_objective 字段，诊断旧模型时按原目标计算。
        objective = getattr(self.cfg, "task_objective", "marginal_likelihood")
        if objective == "posterior_expected_nll":
            # 截图给的是逐点平均 NLL。以 -m * L_hat 替换 log Z 的任务数据项，
            # 保留总对数似然的尺度及原有 1/(m+1) 系数。
            task_log_score = -m * posterior_expected_nll(yn, mean, f, self.noise)
        elif objective == "marginal_likelihood":
            task_log_score = low_rank_log_prob(yn, mean, f, self.noise)
        else:
            raise ValueError(f"Unknown PACOH task_objective: {objective}")
        # lambda=n, beta=m -> lambda/(n*beta+lambda)=1/(m+1)。
        # 随机抽任务而不抽任务内数据，n/B 恢复任务总和的无偏估计。
        # Original target with the Gaussian hyperprior retained for reference:
        # score_target = -(self.particles / self.hyper_std).square().sum(-1) / 2
        # score_target = score_target + (n_tasks / len(x)) * task_log_score.sum(-1) / (m + 1)
        score_target = (n_tasks / len(x)) * task_log_score.sum(-1) / (m + 1)
        if getattr(self.cfg, "pacoh_use_hyperprior", False):
            score_target = score_target - (self.particles / self.hyper_std).square().sum(-1) / 2
        return score_target, task_log_score

    def new_recursive_estimator(self, batch_size=1):
        """为新任务创建独立递推状态；估计器固定当前粒子和归一化参数。"""
        from .recursive import RecursivePACOH

        return RecursivePACOH(self, batch_size=batch_size)

    def predict(self, x, context_x=None, context_y=None):
        """使用白化特征 F=Phi L 预测，P0=L L^T。

        原模型 theta~N(0,P0) 等价于 theta=L z、z~N(0,I)。
        以下 weights 是 z 的后验均值，因此均值为 mu+F weights；
        原坐标权重均值应为 L weights，不能把 weights 直接乘原始 Phi。
        """
        mean, f = self.outputs((x - self.x_center) / self.x_scale)
        mean, f = mean.double(), f.double()
        if context_x is None:
            variance = f.square().sum(-1, keepdim=True)
        else:
            cm, cf = self.outputs((context_x - self.x_center) / self.x_scale)
            cf = cf.double()
            residual = ((context_y - self.y_center) / self.y_scale - cm).double()
            weights, chol, _ = _weight_posterior(cf, residual, self.noise.double().square())
            mean = mean + f @ weights
            variance = (
                (f * torch.cholesky_solve(f.transpose(-1, -2), chol).transpose(-1, -2))
                .sum(-1, keepdim=True)
                .clamp_min(0)
            )
        return self._prediction_result(mean, variance)

    def _prediction_result(self, mean, variance):
        """批量与递推预测共用：恢复物理单位，再应用等权混合全方差公式。"""
        means = mean * self.y_scale + self.y_center
        variances = variance * self.y_scale.square()
        between = means.var(0, unbiased=False)
        within = variances.mean(0)
        # 全方差公式。认知不确定性包含任务内 latent GP 与超后验粒子差异。
        # 两项分别输出；观测噪声仅加在 observation_var 中。
        return dict(
            mean=means.mean(0),
            particle_means=means,
            particle_variances=variances,
            between_prior_var=between,
            within_gp_var=within,
            latent_var=between + within,
            observation_var=between + within + (self.noise * self.y_scale).square(),
        )

"""固定 PACOH 粒子，递推估计每个新任务的白化低秩权重。"""

import copy

import torch
from common.gp_prior_learn.prior_learn import recursive_parameter_update


class RecursivePACOH:
    """信息形式的递推贝叶斯线性估计，不保存历史观测。

    F=Phi L，P0=L L^T，y=mu+F z+noise，z~N(0,I)。
    保存每组白化权重的后验均值和协方差，基础更新函数不持有状态。
    单组权重递推调用共享 common.gp_prior_learn.prior_learn 中的函数。
    本层仅管理 K 个粒子、B 个任务及前传/归一化/混合预测。
    更新后的后验与一次性批量条件推断等价。
    每个数据块只计算新增观测；状态空间 O(K*B*r²)，与历史长度无关。
    不含遗忘因子或过程噪声：用于同一任务的固定权重识别。
    """

    def __init__(self, model, batch_size=1):
        # 快照防止训练/外部修改粒子后，历史信息与新特征不属于同一模型。
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.reset(batch_size)

    @torch.no_grad()
    def reset(self, batch_size=None):
        """清空识别历史；保留创建估计器时的模型快照。"""
        if batch_size is None:
            batch_size = self.batch_size
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.batch_size = batch_size
        k, r = self.model.cfg.n_particles, self.model.cfg.dz
        device = self.model.particles.device
        # 仅本层管理粒子/任务状态，每项是 (均值 (r,1), 协方差 (r,r))。
        self.parameter_states = [
            [
                (
                    torch.zeros(r, 1, device=device, dtype=torch.float64),
                    torch.eye(r, device=device, dtype=torch.float64),
                )
                for _ in range(batch_size)
            ]
            for _ in range(k)
        ]
        self._num_observations = 0
        return self

    def _x_tensor(self, x):
        x = torch.as_tensor(x, device=self.model.particles.device, dtype=self.model.particles.dtype)
        # 单任务支持 (dx,) 单点、(N,dx) 数据块；多任务使用 (B,N,dx)。
        if x.ndim == 1:
            x = x.reshape(1, 1, -1)
        elif x.ndim == 2:
            x = x.unsqueeze(0)
        if x.ndim != 3 or x.shape[0] != self.batch_size or x.shape[-1] != self.model.cfg.dx:
            raise ValueError("x must have shape (B,N,dx); (N,dx) or (dx,) requires B=1")
        if x.shape[1] < 1 or not torch.isfinite(x).all():
            raise ValueError("x must contain at least one finite observation per task")
        return x

    @torch.no_grad()
    def update(self, x, y):
        """输入物理单位的新观测，累计一次；不要重复传入已更新的历史段。

        x: (B,N,dx)，y: (B,N,1)；单任务还支持 x:(N,dx)、y:(N,1)/(N,)。
        单点可传 x:(dx,)、y:标量；支持链式调用 update(...).predict(...)。
        """
        x = self._x_tensor(x)
        y = torch.as_tensor(y, device=x.device, dtype=x.dtype)
        if self.batch_size == 1:
            if y.ndim == 0:
                y = y.reshape(1, 1, 1)
            elif y.ndim == 1:
                y = y.reshape(1, -1, 1)
            elif y.ndim == 2:
                y = y.unsqueeze(0)
        if y.shape != (*x.shape[:2], 1) or not torch.isfinite(y).all():
            raise ValueError("y must be finite and match x with shape (B,N,1)")
        mu, features = self.model.outputs((x - self.model.x_center) / self.model.x_scale)
        f = features.double()  # (K,B,N,r)，已经吸收 P0 因子，先验精度是 I。
        residual = ((y - self.model.y_center) / self.model.y_scale).double() - mu.double()
        for particle in range(self.model.cfg.n_particles):
            for task in range(self.batch_size):
                mean, cov = self.parameter_states[particle][task]
                self.parameter_states[particle][task] = recursive_parameter_update(
                    f[particle, task],
                    residual[particle, task],
                    mean,
                    cov,
                    self.model.noise.double().square(),
                )
        self._num_observations += x.shape[1]
        return self

    @torch.no_grad()
    def predict(self, x):
        """只查询当前后验，不累计观测；返回字段与 PACOH.predict 相同。"""
        x = self._x_tensor(x)
        mu, features = self.model.outputs((x - self.model.x_center) / self.model.x_scale)
        f = features.double()  # (K,B,M,r)。
        particle_means, particle_variances = [], []
        for particle in range(self.model.cfg.n_particles):
            task_means, task_variances = [], []
            for task in range(self.batch_size):
                weights, cov = self.parameter_states[particle][task]
                feature = f[particle, task]
                correction = feature @ weights
                variance = (feature * (feature @ cov)).sum(-1, keepdim=True).clamp_min(0)
                task_means.append(mu[particle, task].double() + correction)
                task_variances.append(variance)
            particle_means.append(torch.stack(task_means))
            particle_variances.append(torch.stack(task_variances))
        return self.model._prediction_result(
            torch.stack(particle_means), torch.stack(particle_variances)
        )

    @property
    def num_observations(self):
        """每个任务累计接收的观测数；各粒子/任务同步更新。"""
        return self._num_observations

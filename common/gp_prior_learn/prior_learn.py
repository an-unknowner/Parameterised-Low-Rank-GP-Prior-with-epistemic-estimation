"""各方法共用的单组参数递推函数；学习策略放在 methods 中。"""

import torch


@torch.no_grad()
def recursive_parameter_update(phi, residual, theta_mean, theta_cov, noise_var):
    """单组参数递推更新：输入上一时刻后验和新增观测，返回新后验。

    residual=phi@theta+noise；phi:(N,r) 或 (r,)，residual:(N,1) 或单点。
    theta_mean:(r,1)，theta_cov:(r,r)，noise_var: 标量方差（不是标准差）。
    调用方显式传递/保存状态；不含粒子维度，不修改输入，不保存历史数据。
    使用双精度低秩信息更新，无遗忘因子；固定网络时与批量识别等价。
    """
    if theta_cov.ndim != 2 or theta_cov.shape[0] != theta_cov.shape[1]:
        raise ValueError("theta_cov must be a single (r,r) matrix")
    cov = theta_cov.to(dtype=torch.float64)
    r = cov.shape[0]
    mean = torch.as_tensor(theta_mean, device=cov.device, dtype=cov.dtype)
    f = torch.as_tensor(phi, device=cov.device, dtype=cov.dtype)
    e = torch.as_tensor(residual, device=cov.device, dtype=cov.dtype)
    variance = torch.as_tensor(noise_var, device=cov.device, dtype=cov.dtype)
    if f.ndim == 1:
        f = f.unsqueeze(0)
    if e.ndim == 0:
        e = e.reshape(1, 1)
    elif e.ndim == 1:
        e = e.unsqueeze(-1)
    if (
        mean.shape != (r, 1)
        or f.ndim != 2
        or f.shape[1] != r
        or f.shape[0] < 1
        or e.shape != (f.shape[0], 1)
    ):
        raise ValueError("Expected mean:(r,1), phi:(N,r), residual:(N,1); no batch dimensions")
    if variance.ndim != 0 or not torch.isfinite(variance) or variance <= 0:
        raise ValueError("noise_var must be a finite positive scalar")
    if not all(torch.isfinite(v).all() for v in (cov, mean, f, e)) or not torch.allclose(
        cov, cov.T
    ):
        raise ValueError("Inputs must be finite and theta_cov must be symmetric")
    prior_chol = torch.linalg.cholesky(cov)  # (r,r)：支持非对角正定协方差。
    precision = torch.cholesky_inverse(prior_chol)  # (r,r)：上一时刻精度 P^-1。
    information = (
        precision @ mean + f.T @ e / variance
    )  # (r,1)：b_new=P^-1 mu+Phi^T residual/sigma²。
    precision = precision + f.T @ f / variance  # (r,r)：A_new=P^-1+Phi^T Phi/sigma²。
    chol = torch.linalg.cholesky(0.5 * (precision + precision.T))
    posterior_mean = torch.cholesky_solve(information, chol)  # (r,1)：mu_new=A_new^-1 b_new。
    posterior_cov = torch.cholesky_inverse(chol)  # (r,r)：P_new=A_new^-1。
    return posterior_mean, 0.5 * (posterior_cov + posterior_cov.T)

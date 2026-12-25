"""三次函数沿用已有 DataGen 的任务分布和数据字典，移除 GUI 依赖。"""

import pickle
import torch


def generate(cfg, method):
    def split(n, m):
        x = (
            torch.randn(n, m, 1) * cfg.x_lim
            if cfg.isRandX
            else torch.linspace(-1, 1, m).reshape(1, m, 1).expand(n, -1, -1)
        )
        x = x.sort(dim=1).values
        phi = torch.cat([x, x**3], dim=-1)
        w = torch.randn(n, 2, 1) * cfg.std_a
        y = phi @ w + 2.0
        return dict(
            x=x.numpy(),
            y=y.numpy(),
            yn=(y + torch.randn_like(y) * cfg.stdM.cpu()).numpy(),
            W=w.numpy(),
            phi=phi.numpy(),
        )

    data = dict(
        train=split(cfg.n_train_traj, cfg.train_samples),
        test=split(cfg.n_test_traj, cfg.test_samples),
    )
    with open(cfg.dataset_path, "wb") as stream:
        pickle.dump(data, stream)
    return data

"""分离方法专用的先验学习；公共核与单组参数递推由 common 提供。"""

from abc import abstractmethod
import argparse
import torch
import torch.nn as nn
from common.gp_prior_learn.ker_net import MlpRBFKer, TfKer, BfnKer
from common.gp_prior_learn.utils import MLP, loglik_mvn, ParamSoftPlus
from common.gp_prior_learn.prior_learn import recursive_parameter_update


class BasePriorLearn(nn.Module):
    def __init__(self, args: argparse.Namespace, x, y):
        super().__init__()

        self.args = args
        self.x = x
        self.y = y

        self.dx = self.args.dx
        self.dy = self.args.dy
        self.dz = self.args.dz

        self.stdM_param = ParamSoftPlus(self.args.stdM, is_train=True)

        self.init_prior()

        self.to(args.device)

    def init_prior(self):
        self.mean = MLP(di=self.dx, do=self.dy, s=32)
        self.init_ker()

    @abstractmethod
    def init_ker(self):
        pass

    @property
    def stdM(self):
        return self.stdM_param().view(-1)


class ExactPL(BasePriorLearn):
    """Using exact likelihood"""

    def __init__(self, args: argparse.Namespace, x, y):
        super().__init__(args, x, y)

    def init_ker(self):
        ker_map = {
            "mlp_rbf": MlpRBFKer,
            "tf": TfKer,
            "bfn": BfnKer,
        }
        if self.args.ker_net not in ker_map:
            raise ValueError(f"Unknown model name: {self.args.ker_net}")
        self.ker = ker_map[self.args.ker_net](self.args)

    def forward(self):
        loss = -self.loglik(self.x, self.y).mean()
        return loss

    def identify_parameters(self, x, y):
        """Identify one parameter distribution for each complete trajectory.

        For ``y = mean(x) + phi(x) theta + noise`` and
        ``theta ~ N(0, P0)``, this returns the batched Gaussian posterior
        ``theta | (x, y)``.  All operations remain in the autograd graph so the
        identification step can be used directly inside the training loss.

        Args:
            x: (*, n, dx), where every item in ``*`` is one trajectory.
            y: (*, n, 1).
        Returns:
            theta_mean: (*, dz, 1)
            theta_cov:  (*, dz, dz)
        """
        if self.dy != 1:
            raise NotImplementedError(
                "Trajectory parameter identification currently requires dy=1."
            )
        if not hasattr(self.ker, "phi") or not hasattr(self.ker, "P0"):
            raise TypeError(
                "Trajectory parameter identification requires a basis-function "
                "kernel exposing phi(x) and P0 (use --ker_net bfn)."
            )

        phi = self.ker.phi(x)  # (*, n, dz)
        residual = y - self.mean(x)  # (*, n, 1)
        noise_var = self.stdM.square().reshape(-1)[0]

        P0 = self.ker.P0.to(device=x.device, dtype=x.dtype)
        P0_inv = torch.linalg.solve(P0, torch.eye(P0.shape[-1], device=x.device, dtype=x.dtype))
        precision = P0_inv + phi.transpose(-1, -2) @ phi / noise_var
        precision = 0.5 * (precision + precision.transpose(-1, -2))

        rhs = phi.transpose(-1, -2) @ residual / noise_var
        theta_mean = torch.linalg.solve(precision, rhs)
        eye = torch.eye(precision.shape[-1], device=x.device, dtype=x.dtype)
        theta_cov = torch.linalg.solve(precision, eye)
        theta_cov = 0.5 * (theta_cov + theta_cov.transpose(-1, -2))
        return theta_mean, theta_cov

    @torch.no_grad()
    def identify_parameters_recursive(self, x, y, theta_mean=None, theta_cov=None):
        """单任务识别接口，与 identify_parameters 返回值一致。

        x:(N,dx)、y:(N,1)，只传新增数据；首次省略状态使用 N(0,P0)。
        后续将上次返回的 theta_mean/theta_cov 传回。网络和噪声在递推期间应固定。
        """
        if self.dy != 1 or x.ndim != 2 or y.shape != (x.shape[0], 1):
            raise ValueError("Single-task recursion requires x:(N,dx), y:(N,1), dy=1")
        if not hasattr(self.ker, "phi") or not hasattr(self.ker, "P0"):
            raise TypeError("Recursive identification requires a basis-function kernel")
        if (theta_mean is None) != (theta_cov is None):
            raise ValueError("Provide both theta_mean and theta_cov, or neither")
        if theta_cov is None:
            theta_cov = self.ker.P0
            theta_mean = torch.zeros(
                theta_cov.shape[-1], 1, device=theta_cov.device, dtype=theta_cov.dtype
            )
        return recursive_parameter_update(
            self.ker.phi(x), y - self.mean(x), theta_mean, theta_cov, self.stdM.square()[0]
        )

    def loglik(self, x, y):
        """
        Identify parameters from each complete trajectory first, then evaluate
        that trajectory under its identified parameter distribution.

        Args:
            x: (*, n, dx)
            y: (*, n, dy)
        Returns:
            l: (*,)
        """

        n, dy = x.shape[-2], y.shape[-1]
        theta_mean, theta_cov = self.identify_parameters(x, y)
        phi = self.ker.phi(x)
        y_pred = self.mean(x) + phi @ theta_mean

        Y = y.reshape(*y.shape[:-2], n * dy)  # (*, n*dy)
        Y_pred = y_pred.reshape(*y.shape[:-2], n * dy)  # (*, n*dy)

        # stdM is a standard deviation; the likelihood needs its variance.
        cov_noise = torch.diag_embed(self.stdM.square())  # (dy, dy)
        Pnoise = torch.kron(torch.eye(n, device=x.device), cov_noise)  # (n*dy, n*dy)

        l = loglik_mvn(Y, Y_pred, Pnoise, phi, theta_cov, flag_chol=True)  # (*,)

        return l

    def res_check(self, x, y):
        loss = -self.loglik(x, y).mean()
        return loss


def PriorLearn(args, **kwargs):
    model_map = {
        "exact": ExactPL,
    }
    if args.model not in model_map:
        raise ValueError(f"Unknown model name: {args.model}")
    return model_map[args.model](args, **kwargs)

from typing import Optional, Union, Tuple, List

import torch
from numpy import ndarray
from torch import Tensor
import torch.nn.functional as F
from abc import ABC, abstractmethod


def clone_required_grad(x: Tensor) -> Tensor:
    """Clone tensor and set requires_grad = True"""
    xnew = torch.tensor(x.detach().cpu().numpy(), device=x.device, requires_grad=True)
    return xnew


def Jacobian(x: Tensor, y: Tensor) -> Tensor:
    """Get Jacobian matrix dy/dx based on torch
    Args:
        x : [tensor]
        y : [tensor]
    Returns:
        J : Jacobian matrxi [tensor]
    """

    y = y.view(-1)
    J = torch.zeros((y.numel(), x.numel())).to(x.device)
    for ii in range(y.numel()):
        yy = y[ii]
        dyy_dx = torch.autograd.grad(
            yy, x, create_graph=True, retain_graph=True, allow_unused=True
        )[0]
        if dyy_dx is None:
            dyy_dx = torch.zeros_like(x)
        J[ii, :] = dyy_dx.view(1, -1)

    return J


def ToTensor(x: Union[ndarray, List, Tensor], device=None, dtype=torch.float32):
    """to tensor"""
    if x is None:
        return x
    else:
        if isinstance(x, torch.Tensor):
            y = x
        else:
            y = torch.tensor(x)

        if dtype is not None:
            y = y.to(dtype)

        if device is not None:
            return y.to(device)

        return y


class IModel(ABC):

    @abstractmethod
    def fun_input(self, x: Tensor, c: Tensor) -> Tuple[Tensor, Optional[Tensor]]:
        """Get GP input
        Args:
            x: system state (..., nx)
            c: system input (..., nc)
        Returns:
            z: GP input (..., nz)
            dzdx: Jacobin of z w.r.t. x (..., nz, nx) or None
        """

        pass

    @abstractmethod
    def fun_tran(
        self, x: Tensor, c: Tensor, f: Tensor
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
        """Transition model, get next system state
        Args:
            x: system state (..., nx)
            c: system input (..., nc)
            f: GP output (..., nf)
        Returns:
            F: next system state (..., nx)
            Ax: Jacobin for system state dF/dx (..., nx, nx) or None
            Af: Jacobin for GP output dF/df (..., nx, nf) or None
        """

        pass

    @abstractmethod
    def fun_meas(self, x: Tensor, c: Tensor) -> Tuple[Tensor, Optional[Tensor]]:
        """Measurement model, get measurement
        Args:
            x: system state (..., nx)
            c: system input (..., nc)
        Returns:
            y: measurement (..., ny)
            Cx: measurement Jacobin dy/dx (..., ny, nx) or None
        """

        pass


class IModelEkf(ABC):

    @abstractmethod
    def fun_tran(
        self, x: Tensor, c: Tensor, w: Tensor
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
        """Transition model, get next system state
        Args:
            x: system state (..., nx)
            c: system input (..., nc)
            w: GP output (..., nf)
        Returns:
            F: next system state (..., nx)
            Ax: Jacobin for system state dF/dx (..., nx, nx) or None
            Aw: Jacobin for GP output dF/df (..., nx, nf) or None
        """

        pass

    @abstractmethod
    def fun_meas(self, x: Tensor, c: Tensor) -> Tuple[Tensor, Optional[Tensor]]:
        """Measurement model, get measurement
        Args:
            x: system state (..., nx)
            c: system input (..., nc)
        Returns:
            y: measurement (..., ny)
            Cx: measurement Jacobin dy/dx (..., ny, nx) or None
        """

        pass


def inv_softplus(x):
    return x + torch.log(-torch.expm1(-x))


def softplus(x):
    return F.softplus(x)


if __name__ == "__main__":
    x = torch.tensor([1.0], requires_grad=True)
    x0 = 1 * x
    z = 2 * x
    y = x0 + z

    print(Jacobian(x, y))
    print(Jacobian(x0, y))

"""Winged-cone control demonstration with AD inversion and backstepping.

The two requested runs share the same controller and plant:

* ``no_pacoh`` uses one learned MAP residual prior per angular axis.
* ``pacoh`` replaces each point prior with a PACOH-SVGD particle mixture.
  Both modes use the same causal recursive task conditioning, and only
  measurements available before the current command are used by the inverse.

The plant is always the independent NumPy Winged_cone implementation.  It is
never differentiated and its true acceleration is not used to calculate the
current command.  The complete nominal-plus-learned acceleration is evaluated
directly, and its local control Jacobian is obtained by centered differences
before damped Newton inversion.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch import nn


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAPER_CODE = ROOT
OUT = HERE / "wingedcone_control_100s_500"
MODEL_DIR = OUT / "models"
DEG = 180.0 / np.pi
DT = 0.02
SUBSTEPS = 4
DEFAULT_SECONDS = 100.0
SURFACE_LIMIT = np.deg2rad(20.0)
B_MOMENT = np.array([3.0e-5, 2.0e-5, 2.0e-5])
JACOBIAN_STEP = np.deg2rad(0.1)

for path in (HERE, ROOT, PAPER_CODE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from models.wingedcone import winged_cone_6dof as aircraft  # noqa: E402
from methods.pacoh_svgd.adapter import build_config as build_pacoh_config  # noqa: E402
from methods.pacoh_svgd.model import PACOH, svgd_direction  # noqa: E402


torch.set_num_threads(1)
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "pdf.fonttype": 42,
    }
)


class DeterministicDynamics(nn.Module):
    """Pooled differentiable dynamics used by the no-PACOH run."""

    def __init__(self, dx: int = 10, dy: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dx, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, dy),
        )
        self.register_buffer("x_center", torch.zeros(dx))
        self.register_buffer("x_scale", torch.ones(dx))
        self.register_buffer("y_center", torch.zeros(dy))
        self.register_buffer("y_scale", torch.ones(dy))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = (x - self.x_center) / self.x_scale
        return self.net(xn) * self.y_scale + self.y_center


def load_training_data(path: Path) -> dict:
    """Use the exact historical Wingedcone tasks from trajectory_v3."""

    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run trajectory_v3.py once to generate Wingedcone tasks."
        )
    import pickle

    with path.open("rb") as stream:
        data = pickle.load(stream)
    required = {"x", "y", "yn", "noise"}
    if not required.issubset(data):
        raise ValueError(f"Wingedcone data is missing {sorted(required - set(data))}")
    return data


def chronological_subset(data: dict, points: int = 500, task_start: int = 0, task_stop: int = 50):
    """Fifty historical tasks and evenly spaced points over the full envelope."""

    ids = np.linspace(0, data["x"].shape[1] - 1, points, dtype=int)
    x = np.asarray(data["x"][task_start:task_stop, ids], dtype=np.float64)
    y = np.asarray(data["yn"][task_start:task_stop, ids], dtype=np.float64)
    return x, y, ids


def nominal_residual_targets(x: np.ndarray, y: np.ndarray):
    """Subtract the deterministic Wingedcone angular dynamics before meta-learning."""

    module = aircraft
    nominal_plant = module.Winged_cone(delta_t=DT, flag_test="full state")
    predictor = NominalPredictor(torch.device("cpu"))
    nominal = np.empty_like(y)
    for task in range(x.shape[0]):
        for point in range(x.shape[1]):
            predictor.set_nominal(nominal_plant, x[task, point])
            query = torch.as_tensor(x[task, point], dtype=torch.float32)
            nominal[task, point] = predictor.nominal_mean(query).detach().numpy()
    return y - nominal


def train_deterministic(
    x: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    steps: int,
    force: bool = False,
) -> DeterministicDynamics:
    path = MODEL_DIR / "deterministic_dynamics.pt"
    if path.exists() and not force:
        saved = torch.load(path, map_location=device, weights_only=True)
        model = DeterministicDynamics().to(device)
        model.load_state_dict(saved["state"])
        return model.eval().requires_grad_(False)

    torch.manual_seed(2401)
    model = DeterministicDynamics().to(device)
    xx = torch.as_tensor(
        x.reshape(-1, x.shape[-1]), device=device, dtype=torch.float32
    )
    yy = torch.as_tensor(
        y.reshape(-1, y.shape[-1]), device=device, dtype=torch.float32
    )
    with torch.no_grad():
        model.x_center.copy_(xx.mean(0))
        model.x_scale.copy_(xx.std(0).clamp_min(1e-6))
        model.y_center.copy_(yy.mean(0))
        model.y_scale.copy_(yy.std(0).clamp_min(1e-6))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-6)
    generator = torch.Generator(device=device).manual_seed(2402)
    history = []
    for step in range(steps):
        ids = torch.randint(len(xx), (min(512, len(xx)),), device=device, generator=generator)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(xx[ids])
        loss = ((prediction - yy[ids]) / model.y_scale).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        if step % 100 == 0 or step == steps - 1:
            history.append([step + 1, float(loss.detach())])
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save({"state": state, "history": history}, path)
    return model.eval().requires_grad_(False)


def pacoh_configuration(
    dx: int,
    noise: float,
    device: torch.device,
    particles: int,
    task_batch_size: int,
):
    cfg = build_pacoh_config()
    cfg.device = str(device)
    cfg.dx = dx
    cfg.dy = 1
    cfg.dz = 6
    cfg.dropout = 0.0
    cfg.n_particles = particles
    cfg.batch_size = task_batch_size
    cfg.task_objective = "marginal_likelihood"
    cfg.flag_normalize = True
    # dx=10 makes the reused MLP substantially wider than the dx=2 Wingrock
    # network.  A tighter zero-centred hyperprior prevents the initial particle
    # functions from exploding purely because of that width increase.
    cfg.prior_std_rho = -3.0
    cfg.stdM = float(noise)
    return cfg


def train_pacoh_axis(
    axis: int,
    x: np.ndarray,
    y: np.ndarray,
    noise: float,
    device: torch.device,
    steps: int,
    particles: int,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    task_batch_size: int,
    force: bool = False,
    config_factory=None,
    model_dir=None,
) -> PACOH:
    path = (model_dir or MODEL_DIR) / f"pacoh_axis_{axis}.pt"
    if path.exists() and not force:
        return load_prior_checkpoint(path, device)

    torch.manual_seed(3100 + axis)
    effective_batch_size = len(x) if task_batch_size == 0 else min(task_batch_size, len(x))
    cfg = (config_factory or pacoh_configuration)(
        x.shape[-1], noise, device, particles, effective_batch_size
    )
    model = PACOH(cfg).to(device)
    xx = torch.as_tensor(x, device=device, dtype=torch.float32)
    yy = torch.as_tensor(y[..., axis : axis + 1], device=device, dtype=torch.float32)
    validation_xx = torch.as_tensor(validation_x, device=device, dtype=torch.float32)
    validation_yy = torch.as_tensor(
        validation_y[..., axis : axis + 1], device=device, dtype=torch.float32
    )
    model.normalize_from(xx, yy)
    optimizer = model.make_optimizer(lr=5e-4)
    history = []
    for step in range(steps):
        ids = torch.randperm(len(xx), device=device)[: cfg.batch_size]
        target, task_score = model.log_target(xx[ids], yy[ids], len(xx))
        score = torch.autograd.grad(target.sum(), model.particles)[0]
        direction, bandwidth = svgd_direction(model.particles, score)
        if not torch.isfinite(direction).all():
            raise FloatingPointError(f"Non-finite PACOH direction on axis {axis}, step {step}")
        optimizer.zero_grad(set_to_none=True)
        model.particles.grad = -direction.detach()
        optimizer.step()
        if step % 100 == 0 or step == steps - 1:
            with torch.no_grad():
                _, validation_score = model.log_target(
                    validation_xx, validation_yy, len(validation_xx)
                )
            history.append(
                {
                    "step": step + 1,
                    "negative_log_target": float(-target.detach().mean()),
                    "negative_log_marginal_per_point": float(
                        -task_score.detach().mean() / x.shape[1]
                    ),
                    "bandwidth": float(bandwidth),
                    "validation_negative_log_marginal_per_point": float(
                        -validation_score.mean() / validation_xx.shape[1]
                    ),
                }
            )
    cfg_dict = copy.deepcopy(vars(cfg))
    cfg_dict["device"] = "cpu"
    cfg_dict["stdM"] = float(noise)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save({"state": state, "cfg": cfg_dict, "history": history}, path)
    return model.eval().requires_grad_(False)


def load_prior_checkpoint(path: Path, device: torch.device) -> PACOH:
    saved = torch.load(path, map_location=device, weights_only=False)
    cfg = SimpleNamespace(**saved["cfg"])
    cfg.device = str(device)
    model = PACOH(cfg).to(device)
    model.load_state_dict(saved["state"])
    return model.eval().requires_grad_(False)


def train_single_prior_axis(
    axis: int,
    x: np.ndarray,
    y: np.ndarray,
    noise: float,
    device: torch.device,
    steps: int,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    task_batch_size: int,
    force: bool = False,
    config_factory=None,
    model_dir=None,
) -> PACOH:
    """MAP/empirical-Bayes mean, Phi and P0 without a PACOH particle mixture."""

    path = (model_dir or MODEL_DIR) / f"single_prior_axis_{axis}.pt"
    if path.exists() and not force:
        return load_prior_checkpoint(path, device)

    torch.manual_seed(4100 + axis)
    effective_batch_size = len(x) if task_batch_size == 0 else min(task_batch_size, len(x))
    cfg = (config_factory or pacoh_configuration)(x.shape[-1], noise, device, 1, effective_batch_size)
    model = PACOH(cfg).to(device)
    xx = torch.as_tensor(x, device=device, dtype=torch.float32)
    yy = torch.as_tensor(y[..., axis : axis + 1], device=device, dtype=torch.float32)
    validation_xx = torch.as_tensor(validation_x, device=device, dtype=torch.float32)
    validation_yy = torch.as_tensor(
        validation_y[..., axis : axis + 1], device=device, dtype=torch.float32
    )
    model.normalize_from(xx, yy)
    optimizer = model.make_optimizer(lr=5e-4)
    history = []
    for step in range(steps):
        ids = torch.randperm(len(xx), device=device)[: cfg.batch_size]
        target, task_score = model.log_target(xx[ids], yy[ids], len(xx))
        optimizer.zero_grad(set_to_none=True)
        (-target.mean()).backward()
        if not torch.isfinite(model.particles.grad).all():
            raise FloatingPointError(
                f"Non-finite single-prior gradient on axis {axis}, step {step}"
            )
        optimizer.step()
        if step % 100 == 0 or step == steps - 1:
            with torch.no_grad():
                _, validation_score = model.log_target(
                    validation_xx, validation_yy, len(validation_xx)
                )
            history.append(
                {
                    "step": step + 1,
                    "negative_log_target": float(-target.detach().mean()),
                    "negative_log_marginal_per_point": float(
                        -task_score.detach().mean() / x.shape[1]
                    ),
                    "bandwidth": float("nan"),
                    "validation_negative_log_marginal_per_point": float(
                        -validation_score.mean() / validation_xx.shape[1]
                    ),
                }
            )
    cfg_dict = copy.deepcopy(vars(cfg))
    cfg_dict["device"] = "cpu"
    cfg_dict["stdM"] = float(noise)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save({"state": state, "cfg": cfg_dict, "history": history}, path)
    return model.eval().requires_grad_(False)


class NominalPredictor:
    """Direct evaluation of the unpulled nominal Wingedcone angular dynamics."""

    def __init__(self, device: torch.device):
        self.device = device
        self.dtype = torch.float32
        self.nominal_plant = None

    def set_nominal(self, nominal_plant, features: np.ndarray):
        self.nominal_plant = nominal_plant

    def nominal_mean(self, x: torch.Tensor) -> torch.Tensor:
        if self.nominal_plant is None:
            raise RuntimeError("set_nominal must be called before nominal_mean")
        values = x.detach().cpu().numpy().reshape(-1)
        h, velocity, alpha, beta = values[:4]
        omega = values[4:7]
        control = values[-3:]
        _, _, _, roll_moment, pitch_moment, yaw_moment = self.nominal_plant.ad.get_force(
            h, velocity, alpha, beta, control, omega, flag_pull=False
        )
        p, q, r = omega
        inertial = np.array(
            [
                (self.nominal_plant.I_yy - self.nominal_plant.I_zz) * q * r,
                (self.nominal_plant.I_zz - self.nominal_plant.I_xx) * p * r,
                (self.nominal_plant.I_xx - self.nominal_plant.I_yy) * p * q,
            ]
        )
        moment = np.array([roll_moment, pitch_moment, yaw_moment])
        inertia = np.array(
            [self.nominal_plant.I_xx, self.nominal_plant.I_yy, self.nominal_plant.I_zz]
        )
        acceleration = (inertial + moment) / inertia
        return torch.as_tensor(acceleration, device=x.device, dtype=x.dtype)

    def mean(self, x: torch.Tensor) -> torch.Tensor:
        return self.nominal_mean(x)

    def update(self, x: np.ndarray, y: np.ndarray):
        return None

    def uncertainty(self, x: np.ndarray):
        return np.zeros(3), np.zeros(3), np.zeros(3)


class PACOHPredictor(NominalPredictor):
    """Three scalar recursive priors; supports one MAP model or a PACOH mixture."""

    def __init__(self, models: list[PACOH]):
        super().__init__(models[0].particles.device)
        self.estimators = [model.new_recursive_estimator(batch_size=1) for model in models]
        self.device = self.estimators[0].model.particles.device
        self.dtype = self.estimators[0].model.particles.dtype

    def _axis_moments(self, estimator, x: torch.Tensor):
        model = estimator.model
        xx = x.to(device=self.device, dtype=self.dtype).reshape(1, 1, -1)
        mu, features = model.outputs((xx - model.x_center) / model.x_scale)
        particle_means = []
        particle_variances = []
        for particle in range(model.cfg.n_particles):
            weight, covariance = estimator.parameter_states[particle][0]
            feature = features[particle, 0, 0].double()
            normalized_mean = mu[particle, 0, 0, 0].double() + feature @ weight[:, 0]
            physical_mean = normalized_mean * model.y_scale[0] + model.y_center[0]
            physical_var = (feature @ covariance @ feature) * model.y_scale[0].square()
            particle_means.append(physical_mean)
            particle_variances.append(physical_var.clamp_min(0.0))
        particle_means = torch.stack(particle_means)
        particle_variances = torch.stack(particle_variances)
        between = particle_means.var(unbiased=False)
        within = particle_variances.mean()
        return particle_means.mean(), between, within

    def mean(self, x: torch.Tensor) -> torch.Tensor:
        moments = [self._axis_moments(estimator, x) for estimator in self.estimators]
        residual = torch.stack([item[0] for item in moments]).to(dtype=self.dtype)
        return self.nominal_mean(x) + residual

    @torch.no_grad()
    def update(self, x: np.ndarray, y: np.ndarray):
        xx = torch.as_tensor(x, device=self.device, dtype=self.dtype)
        nominal = self.nominal_mean(xx).detach().cpu().numpy()
        residual = np.asarray(y) - nominal
        for axis, estimator in enumerate(self.estimators):
            estimator.update(x, float(residual[axis]))

    @torch.no_grad()
    def uncertainty(self, x: np.ndarray):
        xx = torch.as_tensor(x, device=self.device, dtype=self.dtype)
        moments = [self._axis_moments(estimator, xx) for estimator in self.estimators]
        between = torch.stack([item[1] for item in moments]).sqrt()
        within = torch.stack([item[2] for item in moments]).sqrt()
        total = torch.stack([item[1] + item[2] for item in moments]).sqrt()
        return (
            between.cpu().numpy(),
            within.cpu().numpy(),
            total.cpu().numpy(),
        )


def reference(t: torch.Tensor):
    """Smooth absolute Euler-angle command and its first two derivatives."""

    scale = torch.as_tensor(np.pi / 180.0, device=t.device, dtype=t.dtype)
    eta = scale * torch.stack(
        (
            1.0 * torch.sin(0.30 * t),
            1.8 + 0.2 * torch.sin(0.20 * t),
            0.5 * torch.sin(0.15 * t),
        )
    )
    dot_eta = scale * torch.stack(
        (
            0.30 * torch.cos(0.30 * t),
            0.04 * torch.cos(0.20 * t),
            0.075 * torch.cos(0.15 * t),
        )
    )
    ddot_eta = scale * torch.stack(
        (
            -0.09 * torch.sin(0.30 * t),
            -0.008 * torch.sin(0.20 * t),
            -0.01125 * torch.sin(0.15 * t),
        )
    )
    return eta, dot_eta, ddot_eta


def euler_rate_matrix(eta: torch.Tensor):
    roll, pitch, _ = eta
    zero = torch.zeros((), device=eta.device, dtype=eta.dtype)
    one = torch.ones((), device=eta.device, dtype=eta.dtype)
    return torch.stack(
        (
            torch.stack((one, torch.tan(pitch) * torch.sin(roll), torch.tan(pitch) * torch.cos(roll))),
            torch.stack((zero, torch.cos(roll), -torch.sin(roll))),
            torch.stack((zero, torch.sin(roll) / torch.cos(pitch), torch.cos(roll) / torch.cos(pitch))),
        )
    )


def backstepping_target(
    eta_np: np.ndarray,
    omega_np: np.ndarray,
    t_value: float,
    device: torch.device,
    reference_fn=reference,
):
    """Strict-feedback virtual rate and desired angular acceleration."""

    eta = torch.as_tensor(eta_np, device=device, dtype=torch.float64).requires_grad_(True)
    omega = torch.as_tensor(omega_np, device=device, dtype=torch.float64)
    tt = torch.tensor(t_value, device=device, dtype=torch.float64, requires_grad=True)
    k1 = torch.diag(torch.tensor([5.0, 5.0, 5.0], device=device, dtype=torch.float64))
    k2 = torch.diag(torch.tensor([40.0, 40.0, 35.0], device=device, dtype=torch.float64))

    def virtual_rate(angle, time_value):
        eta_d, dot_eta_d, _ = reference_fn(time_value)
        return torch.linalg.solve(
            euler_rate_matrix(angle), dot_eta_d - k1 @ (angle - eta_d)
        )

    omega_c = virtual_rate(eta, tt)
    jac_eta = torch.autograd.functional.jacobian(lambda angle: virtual_rate(angle, tt), eta)
    jac_t = torch.autograd.functional.jacobian(lambda time_arg: virtual_rate(eta, time_arg), tt)
    eta_dot = euler_rate_matrix(eta) @ omega
    dot_omega_c = jac_eta @ eta_dot + jac_t
    eta_d, _, _ = reference_fn(tt)
    e1 = eta - eta_d
    e2 = omega - omega_c
    desired = dot_omega_c - euler_rate_matrix(eta).T @ (k1 @ e1) - k2 @ e2
    lyapunov = 0.5 * (e1 @ e1 + e2 @ e2)
    return (
        desired.detach().cpu().numpy(),
        eta_d.detach().cpu().numpy(),
        omega_c.detach().cpu().numpy(),
        float(lyapunov.detach()),
    )


def feature_vector(module, state: np.ndarray, control: np.ndarray):
    alpha, beta, _ = module.get_aerodynamic_angles(*state[[4, 5, 6, 7, 8], 0])
    return np.r_[
        -state[2, 0],
        state[3, 0],
        alpha,
        beta,
        state[9:12, 0],
        np.asarray(control).reshape(3),
    ]


def cal_fM_gM(prediction, surface):
    """Return fM, gM for the local model fM + gM @ u at surface."""
    columns = []
    for axis in range(3):
        plus = surface.clone()
        minus = surface.clone()
        plus[axis] = torch.clamp(
            surface[axis] + JACOBIAN_STEP, -SURFACE_LIMIT, SURFACE_LIMIT
        )
        minus[axis] = torch.clamp(
            surface[axis] - JACOBIAN_STEP, -SURFACE_LIMIT, SURFACE_LIMIT
        )
        denominator = (plus[axis] - minus[axis]).clamp_min(1e-9)
        columns.append((prediction(plus) - prediction(minus)) / denominator)
    gM = torch.stack(columns, dim=1)
    fM = prediction(surface) - gM @ surface
    return fM, gM



def dynamic_inverse(
    predictor,
    state_features: np.ndarray,
    target: np.ndarray,
    initial_control: np.ndarray,
    iterations: int = 4,
):
    """Damped Newton inverse of the directly evaluated composite model."""

    device = predictor.device
    dtype = predictor.dtype
    fixed = torch.as_tensor(state_features[:7], device=device, dtype=dtype)
    desired = torch.as_tensor(target, device=device, dtype=dtype)
    control = torch.as_tensor(initial_control, device=device, dtype=dtype).clone()
    damping = torch.as_tensor(5e-3, device=device, dtype=dtype)
    identity = torch.eye(3, device=device, dtype=dtype)

    def prediction(surface):
        return predictor.mean(torch.cat((fixed, surface)))

    jacobian = torch.zeros((3, 3), device=device, dtype=dtype)
    for _ in range(iterations):
        control = control.detach()
        fM, jacobian = cal_fM_gM(prediction, control)
        predicted = fM + jacobian @ control
        residual = desired - predicted
        gram = jacobian @ jacobian.T + damping * identity
        step = jacobian.T @ torch.linalg.solve(gram, residual)
        step = torch.clamp(step, -np.deg2rad(4.0), np.deg2rad(4.0))
        control = torch.clamp(control + 0.8 * step, -SURFACE_LIMIT, SURFACE_LIMIT)
    predicted = prediction(control).detach()
    residual = desired - predicted
    singular_values = torch.linalg.svdvals(jacobian.detach())
    condition = float(
        (singular_values.max() / singular_values.min().clamp_min(1e-9)).detach().cpu()
    )
    return (
        control.detach().cpu().numpy(),
        predicted.cpu().numpy(),
        float(torch.linalg.vector_norm(residual).detach().cpu()),
        condition,
    )


def rk4_step(plant, state: np.ndarray, dt: float, substeps: int):
    h = dt / substeps
    value = state.copy()
    for _ in range(substeps):
        k1 = plant.dynamics(value)
        k2 = plant.dynamics(value + 0.5 * h * k1)
        k3 = plant.dynamics(value + 0.5 * h * k2)
        k4 = plant.dynamics(value + h * k3)
        value = value + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return value


def simulate(mode: str, predictor, seconds: float, seed: int = 707, reference_fn=reference):
    module = aircraft
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    plant = module.Winged_cone(
        delta_t=DT,
        flag_test="full state",
        W_force=1.0 + rng.normal(0.0, 0.15, 3),
        W_moment=1.0 + rng.normal(0.0, 0.20, 3),
        b_moment=B_MOMENT,
    )
    nominal_plant = module.Winged_cone(delta_t=DT, flag_test="full state")
    rows = []
    steps = int(round(seconds / DT))
    previous_model_error = np.zeros(3)
    for step in range(steps):
        t_value = step * DT
        state = plant.x.copy()
        eta = state[6:9, 0]
        omega = state[9:12, 0]
        target, eta_ref, omega_ref, lyapunov = backstepping_target(
            eta, omega, t_value, predictor.device, reference_fn
        )
        current_features = feature_vector(module, state, plant.u[:, 0])
        predictor.set_nominal(nominal_plant, current_features)
        control, model_prediction, inverse_residual, jac_condition = dynamic_inverse(
            predictor, current_features, target, plant.u[:, 0]
        )
        command_features = feature_vector(module, state, control)
        between, within, epistemic = predictor.uncertainty(command_features)

        plant.u = control.reshape(3, 1)
        plant.actuator_update()
        true_acceleration = plant.dynamics(state)[9:12, 0]
        prediction_error = true_acceleration - model_prediction
        plant.dot_omg_old = true_acceleration.reshape(3, 1)
        new_state = rk4_step(plant, state, DT, SUBSTEPS)
        if (
            not np.isfinite(new_state).all()
            or new_state[3, 0] <= 0.0
            or new_state[2, 0] >= 0.0
            or abs(new_state[7, 0]) >= np.deg2rad(80.0)
        ):
            raise RuntimeError(f"{mode} became invalid at t={t_value:.3f} s: {new_state.ravel()}")
        plant.x = new_state
        plant.sensor_update()
        plant.t += DT
        predictor.update(command_features, true_acceleration)

        alpha, beta, _ = module.get_aerodynamic_angles(*state[[4, 5, 6, 7, 8], 0])
        rows.append(
            {
                "mode": mode,
                "t": t_value,
                "x_ft": state[0, 0],
                "y_ft": state[1, 0],
                "h_ft": -state[2, 0],
                "V_ft_s": state[3, 0],
                "roll_rad": eta[0],
                "pitch_rad": eta[1],
                "yaw_rad": eta[2],
                "roll_ref_rad": eta_ref[0],
                "pitch_ref_rad": eta_ref[1],
                "yaw_ref_rad": eta_ref[2],
                "p_rad_s": omega[0],
                "q_rad_s": omega[1],
                "r_rad_s": omega[2],
                "p_ref_rad_s": omega_ref[0],
                "q_ref_rad_s": omega_ref[1],
                "r_ref_rad_s": omega_ref[2],
                "alpha_rad": alpha,
                "beta_rad": beta,
                "delta_a_rad": control[0],
                "delta_e_rad": control[1],
                "delta_r_rad": control[2],
                "true_p_dot": true_acceleration[0],
                "true_q_dot": true_acceleration[1],
                "true_r_dot": true_acceleration[2],
                "pred_p_dot": model_prediction[0],
                "pred_q_dot": model_prediction[1],
                "pred_r_dot": model_prediction[2],
                "prediction_error_norm": float(np.linalg.norm(prediction_error)),
                "previous_prediction_error_norm": float(np.linalg.norm(previous_model_error)),
                "attitude_error_norm_deg": float(np.linalg.norm((eta - eta_ref) * DEG)),
                "rate_error_norm_deg_s": float(np.linalg.norm((omega - omega_ref) * DEG)),
                "epistemic_std_norm": float(np.linalg.norm(epistemic)),
                "between_particle_std_norm": float(np.linalg.norm(between)),
                "within_task_std_norm": float(np.linalg.norm(within)),
                "inverse_residual_norm": inverse_residual,
                "inverse_jacobian_condition": jac_condition,
                "lyapunov_candidate": lyapunov,
            }
        )
        previous_model_error = prediction_error
    return pd.DataFrame(rows)


def save_figure(fig, stem: str):
    fig.tight_layout()
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    fig.savefig(OUT / f"{stem}.pdf")
    plt.close(fig)


def plot_states(frame: pd.DataFrame, mode: str):
    t = frame.t.to_numpy()
    colors = ["#2E86AB", "#E45756", "#4C956C"]
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 7.0), sharex=True)
    for value, ref_value, label, color in zip(
        ["roll_rad", "pitch_rad", "yaw_rad"],
        ["roll_ref_rad", "pitch_ref_rad", "yaw_ref_rad"],
        ["roll", "pitch", "yaw"],
        colors,
    ):
        axes[0, 0].plot(t, frame[value] * DEG, color=color, label=label)
        axes[0, 0].plot(t, frame[ref_value] * DEG, color=color, ls="--", alpha=0.65)
    axes[0, 0].set(ylabel="Attitude (deg)", title="Attitude tracking")
    axes[0, 0].legend(ncol=3, frameon=False)

    for value, label, color in zip(["p_rad_s", "q_rad_s", "r_rad_s"], ["p", "q", "r"], colors):
        axes[0, 1].plot(t, frame[value] * DEG, color=color, label=label)
    axes[0, 1].set(ylabel="Angular rate (deg/s)", title="Body rates")
    axes[0, 1].legend(ncol=3, frameon=False)

    axes[1, 0].plot(t, frame.V_ft_s, color="#5B5F97")
    axes[1, 0].set(ylabel="Speed (ft/s)", title="Translational states")
    altitude = axes[1, 0].twinx()
    altitude.plot(t, frame.h_ft, color="#F28E2B", alpha=0.8)
    altitude.set_ylabel("Altitude (ft)")

    axes[1, 1].plot(t, frame.alpha_rad * DEG, label=r"$\alpha$", color="#2E86AB")
    axes[1, 1].plot(t, frame.beta_rad * DEG, label=r"$\beta$", color="#E45756")
    axes[1, 1].set(ylabel="Aerodynamic angle (deg)", title="Aerodynamic angles")
    axes[1, 1].legend(frameon=False)

    for value, label, color in zip(
        ["delta_a_rad", "delta_e_rad", "delta_r_rad"],
        [r"$\delta_a$", r"$\delta_e$", r"$\delta_r$"],
        colors,
    ):
        axes[2, 0].plot(t, frame[value] * DEG, label=label, color=color)
    axes[2, 0].axhline(20, color="k", lw=0.7, ls=":")
    axes[2, 0].axhline(-20, color="k", lw=0.7, ls=":")
    axes[2, 0].set(
        xlabel="Time (s)", ylabel="Surface (deg)", title="Centered-secant dynamic inverse"
    )
    axes[2, 0].legend(ncol=3, frameon=False)

    axes[2, 1].semilogy(t, np.maximum(frame.lyapunov_candidate, 1e-12), label="V")
    axes[2, 1].semilogy(
        t,
        np.maximum(frame.inverse_residual_norm, 1e-12),
        label=r"$\|\dot\omega_d-\hat f(x,u)\|$",
    )
    axes[2, 1].set(xlabel="Time (s)", ylabel="Magnitude", title="Closed-loop diagnostics")
    axes[2, 1].legend(frameon=False)
    save_figure(fig, f"{mode}_states")


def plot_trajectory(frame: pd.DataFrame, mode: str):
    fig = plt.figure(figsize=(5.2, 4.2))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(frame.x_ft, frame.y_ft, frame.h_ft, color="#2E86AB", lw=1.8)
    ax.scatter(frame.x_ft.iloc[0], frame.y_ft.iloc[0], frame.h_ft.iloc[0], color="#4C956C", s=35, label="start")
    ax.scatter(frame.x_ft.iloc[-1], frame.y_ft.iloc[-1], frame.h_ft.iloc[-1], color="#E45756", s=35, label="end")
    ax.set(xlabel="x (ft)", ylabel="y (ft)", zlabel="altitude (ft)", title=f"Wingedcone trajectory: {mode}")
    ax.legend(frameon=False)
    save_figure(fig, f"{mode}_trajectory_3d")


def rolling_rms(values: np.ndarray, window: int):
    squared = pd.Series(np.square(values))
    return np.sqrt(squared.rolling(window, min_periods=max(2, window // 4)).mean()).to_numpy()


def plot_uncertainty_relationship(frame: pd.DataFrame):
    t = frame.t.to_numpy()
    uncertainty = frame.epistemic_std_norm.to_numpy()
    model_error = frame.prediction_error_norm.to_numpy()
    tracking = frame.attitude_error_norm_deg.to_numpy()
    window = max(5, int(round(0.5 / DT)))
    roll_tracking = rolling_rms(tracking, window)
    roll_uncertainty = rolling_rms(uncertainty, window)
    valid = np.isfinite(roll_tracking) & np.isfinite(roll_uncertainty)
    rho_model = float(spearmanr(uncertainty, model_error).statistic)
    rho_tracking = float(spearmanr(roll_uncertainty[valid], roll_tracking[valid]).statistic)

    fig, axes = plt.subplots(3, 1, figsize=(6.8, 7.0))
    axes[0].plot(t, tracking, color="#2E86AB", label="attitude error")
    twin = axes[0].twinx()
    twin.plot(t, uncertainty, color="#E45756", alpha=0.75, label="epistemic std")
    axes[0].set(ylabel="Tracking error (deg)", title="Performance and predicted epistemic uncertainty")
    twin.set_ylabel(r"Epistemic std of $\dot\omega$ (rad/s$^2$)")

    axes[1].plot(t, model_error, color="#5B5F97", label="one-step model error")
    axes[1].plot(t, uncertainty, color="#E45756", alpha=0.8, label="predicted epistemic std")
    axes[1].set(
        ylabel=r"rad/s$^2$",
        title=f"Prediction error relation (Spearman rho={rho_model:.3f})",
    )
    axes[1].legend(frameon=False)

    scatter = axes[2].scatter(uncertainty, model_error, c=t, s=9, cmap="viridis", alpha=0.75)
    axes[2].set(
        xlabel=r"Predicted epistemic std (rad/s$^2$)",
        ylabel=r"Observed model error (rad/s$^2$)",
        title=f"Uncertainty as an error indicator; rolling tracking rho={rho_tracking:.3f}",
    )
    fig.colorbar(scatter, ax=axes[2], label="Time (s)")
    save_figure(fig, "pacoh_uncertainty_performance")
    return rho_model, rho_tracking


def summarize(frame: pd.DataFrame, mode: str):
    attitude_components = np.column_stack(
        [
            (frame.roll_rad - frame.roll_ref_rad) * DEG,
            (frame.pitch_rad - frame.pitch_ref_rad) * DEG,
            (frame.yaw_rad - frame.yaw_ref_rad) * DEG,
        ]
    )
    surfaces = frame[["delta_a_rad", "delta_e_rad", "delta_r_rad"]].to_numpy() * DEG
    return {
        "mode": mode,
        "completed_seconds": float(frame.t.iloc[-1] + DT),
        "finite": bool(np.isfinite(frame.select_dtypes(include=[np.number])).all().all()),
        "attitude_rmse_deg": float(np.sqrt(np.mean(attitude_components**2))),
        "max_attitude_error_norm_deg": float(frame.attitude_error_norm_deg.max()),
        "final_attitude_error_norm_deg": float(frame.attitude_error_norm_deg.iloc[-1]),
        "max_surface_deg": float(np.max(np.abs(surfaces))),
        "min_speed_ft_s": float(frame.V_ft_s.min()),
        "min_altitude_ft": float(frame.h_ft.min()),
        "max_lyapunov_candidate": float(frame.lyapunov_candidate.max()),
        "final_lyapunov_candidate": float(frame.lyapunov_candidate.iloc[-1]),
        "mean_inverse_residual_rad_s2": float(frame.inverse_residual_norm.mean()),
        "mean_prediction_error_rad_s2": float(frame.prediction_error_norm.mean()),
    }


def write_report(summaries: list[dict], rho_model: float, rho_tracking: float, args):
    table = pd.DataFrame(summaries).set_index("mode")
    columns = list(table.columns)
    table_lines = [
        "| mode | " + " | ".join(columns) + " |",
        "|---|" + "|".join(["---:"] * len(columns)) + "|",
    ]
    for name, row in table.iterrows():
        values = []
        for value in row:
            if isinstance(value, (bool, np.bool_)):
                values.append(str(bool(value)))
            elif isinstance(value, (float, np.floating)):
                values.append(f"{float(value):.5g}")
            else:
                values.append(str(value))
        table_lines.append(f"| {name} | " + " | ".join(values) + " |")
    markdown_table = "\n".join(table_lines)
    lines = [
        "# Wingedcone learned dynamic-inversion control experiment",
        "",
        "Both runs use the same strict-feedback backstepping law.  The virtual body-rate command is "
        "obtained from Euler kinematics; its derivative is evaluated by automatic differentiation.  "
        "The complete nominal + m + phi^T theta angular-acceleration predictor is evaluated directly.  "
        "Its local derivative with respect to the three control surfaces is obtained by a 0.1 deg centered "
        "difference at every Newton iteration; no precomputed nominal effectiveness matrix is substituted "
        "into the acceleration prediction.  A damped Newton solve supplies the dynamic inverse.",
        "",
        "The no-PACOH run uses one learned MAP/empirical-Bayes residual prior per axis (mean, Phi, P0) "
        "with the same causal recursive conditioning as the PACOH run.  The PACOH run replaces each "
        "single prior with five SVGD hyper-posterior particles.  The true plant acceleration "
        "is recorded after the command and is only used for the next recursive update and evaluation.",
        "",
        "## Empirical boundedness evidence",
        "",
        markdown_table,
        "",
        "The simulated state remained finite for the requested horizon, speed and altitude stayed "
        "positive, and all surfaces respected the 20 deg hard bound.  This is numerical closed-loop "
        "stability evidence, not a global proof for the nonlinear airframe.",
        "",
        "For the ideal inverse, V=0.5(||e1||^2+||e2||^2) gives "
        "Vdot=-e1^T K1 e1-e2^T K2 e2.  Learned inverse error enters as the bounded term e2^T d; "
        "therefore bounded model/inversion error yields practical (ultimate-bounded) stability.  The "
        "saved diagnostics expose V, d and actuator saturation so the premise is auditable.",
        "",
        "## PACOH uncertainty diagnostic",
        "",
        f"Spearman correlation between predicted epistemic standard deviation and observed one-step "
        f"angular-acceleration error: {rho_model:.4f}.  The correlation between 0.5 s rolling "
        f"epistemic standard deviation and rolling attitude error is {rho_tracking:.4f}.  Correlation "
        "is reported descriptively and is not interpreted as causation.",
        "",
        f"Training: PACOH residual prior {args.pacoh_steps} steps per axis; "
        f"{args.particles} SVGD particles; seed 101 historical tasks; seed 707 control plant.",
    ]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS)
    parser.add_argument("--pacoh-steps", type=int, default=2000)
    parser.add_argument("--particles", type=int, default=5)
    parser.add_argument("--points-per-task", type=int, default=500)
    parser.add_argument("--train-tasks", type=int, default=50)
    parser.add_argument("--validation-tasks", type=int, default=20)
    parser.add_argument(
        "--task-batch-size",
        type=int,
        default=16,
        help="Number of tasks per optimizer step; use 0 for all training tasks.",
    )
    parser.add_argument(
        "--data-file",
        type=Path,
        default=ROOT / "outputs/wingedcone_control/data/flight_101.pkl",
    )
    parser.add_argument("--output-name", default="wingedcone_control_100s_500")
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def main():
    global OUT, MODEL_DIR
    args = parse_args()
    OUT = ROOT / "outputs/wingedcone_control" / args.output_name
    MODEL_DIR = OUT / "models"
    OUT.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    data_path = args.data_file.resolve()
    data = load_training_data(data_path)
    required_tasks = args.train_tasks + args.validation_tasks
    if data["x"].shape[0] < required_tasks:
        raise ValueError(
            f"Need {required_tasks} tasks but {data_path} contains only {data['x'].shape[0]}"
        )
    x, y, ids = chronological_subset(
        data, points=args.points_per_task, task_start=0, task_stop=args.train_tasks
    )
    validation_x, validation_y, validation_ids = chronological_subset(
        data,
        points=args.points_per_task,
        task_start=args.train_tasks,
        task_stop=required_tasks,
    )
    started = time.perf_counter()
    residual_y = nominal_residual_targets(x, y)
    validation_residual_y = nominal_residual_targets(validation_x, validation_y)
    residual_scale = residual_y.std(axis=(0, 1))
    likelihood_noise = np.maximum(np.asarray(data["noise"]), 0.08 * residual_scale)
    pacoh_models = [
        train_pacoh_axis(
            axis,
            x,
            residual_y,
            float(likelihood_noise[axis]),
            device,
            args.pacoh_steps,
            args.particles,
            validation_x,
            validation_residual_y,
            args.task_batch_size,
            force=args.force_train,
        )
        for axis in range(3)
    ]
    single_prior_models = [
        train_single_prior_axis(
            axis,
            x,
            residual_y,
            float(likelihood_noise[axis]),
            device,
            args.pacoh_steps,
            validation_x,
            validation_residual_y,
            args.task_batch_size,
            force=args.force_train,
        )
        for axis in range(3)
    ]
    training_seconds = time.perf_counter() - started
    test_rng = np.random.default_rng(707)
    test_w_force = 1.0 + test_rng.normal(0.0, 0.15, 3)
    test_w_moment = 1.0 + test_rng.normal(0.0, 0.20, 3)
    protocol = {
        "experiment_label": (
            f"CORRECTED_FAIR_ABLATION_{args.train_tasks}_TRAIN_TASKS"
        ),
        "historical_data": str(data_path),
        "historical_tasks": args.train_tasks,
        "points_per_task": int(len(ids)),
        "point_indices": ids.tolist(),
        "validation_tasks": args.validation_tasks,
        "validation_points_per_task": int(len(validation_ids)),
        "validation_task_indices": [args.train_tasks, required_tasks - 1],
        "control_dt_seconds": DT,
        "rk4_substeps": SUBSTEPS,
        "horizon_seconds": args.seconds,
        "surface_limit_deg": 20.0,
        "pacoh_particles": args.particles,
        "pacoh_training_steps_per_axis": args.pacoh_steps,
        "pacoh_task_batch_size": (
            args.train_tasks if args.task_batch_size == 0 else args.task_batch_size
        ),
        "pacoh_full_task_batch": args.task_batch_size == 0,
        "pacoh_task_objective": "marginal_likelihood",
        "pacoh_likelihood_noise_rad_s2": likelihood_noise.tolist(),
        "pacoh_hyperprior_std_rho": -3.0,
        "pacoh_residual_rank": 6,
        "pacoh_uncertainty_gated_compensation": False,
        "learned_residual_hard_clipping": False,
        "nominal_model": "unpulled Wingedcone angular dynamics (flag_pull=False)",
        "test_force_pull_std": 0.15,
        "test_moment_pull_std": 0.20,
        "test_plant_seed": 707,
        "test_W_force": test_w_force.tolist(),
        "test_W_moment": test_w_moment.tolist(),
        "test_additive_moment_coefficient": B_MOMENT.tolist(),
        "inverse_jacobian_method": "0.1 deg centered difference of nominal + m + phi^T theta",
        "no_pacoh_model": (
            "one MAP/empirical-Bayes mean-Phi-P0 residual prior per axis with "
            "the same causal recursive Bayesian update"
        ),
        "no_pacoh_particles_per_axis": 1,
        "pacoh_target": "full pulled dynamics minus unpulled nominal dynamics",
        "device": str(device),
        "training_or_loading_seconds": training_seconds,
        "causal_control": True,
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    if args.train_only:
        print(json.dumps(protocol, indent=2))
        return

    no_pacoh = simulate(
        "no_pacoh", PACOHPredictor(single_prior_models), args.seconds, seed=707
    )
    pacoh = simulate("pacoh", PACOHPredictor(pacoh_models), args.seconds, seed=707)
    no_pacoh.to_csv(OUT / "no_pacoh_timeseries.csv", index=False)
    pacoh.to_csv(OUT / "pacoh_timeseries.csv", index=False)
    for mode, frame in (("no_pacoh", no_pacoh), ("pacoh", pacoh)):
        plot_states(frame, mode)
        plot_trajectory(frame, mode)
    rho_model, rho_tracking = plot_uncertainty_relationship(pacoh)
    summaries = [summarize(no_pacoh, "no_pacoh"), summarize(pacoh, "pacoh")]
    pd.DataFrame(summaries).to_csv(OUT / "summary.csv", index=False)
    write_report(summaries, rho_model, rho_tracking, args)
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"PACOH uncertainty/model-error Spearman rho: {rho_model:.4f}")
    print(f"PACOH rolling uncertainty/tracking Spearman rho: {rho_tracking:.4f}")
    print(f"Outputs: {OUT}")


if __name__ == "__main__":
    main()

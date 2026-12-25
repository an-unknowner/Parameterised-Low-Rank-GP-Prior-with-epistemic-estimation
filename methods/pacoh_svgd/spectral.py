import argparse
import math


def add_spectral_args(parser, enabled=False, *, overrides_only=False):
    switch = argparse.SUPPRESS if overrides_only else enabled
    limit = argparse.SUPPRESS if overrides_only else 2.
    parser.add_argument("--spectral", action=argparse.BooleanOptionalAction, default=switch,
                        help="Clip each mean and feature matrix after optimizer updates")
    parser.add_argument("--mean-limit", type=float, default=limit)
    parser.add_argument("--feature-limit", type=float, default=limit)


def spectral_limits(cfg):
    legacy = getattr(cfg, "spectral_limit", None)
    if not getattr(cfg, "spectral", legacy is not None):
        return {}
    limits = {"mean.": getattr(cfg, "mean_limit", legacy),
              "ker.phi.": getattr(cfg, "feature_limit", legacy)}
    if any(v is None or not math.isfinite(v) or v <= 0 for v in limits.values()):
        raise ValueError("Spectral limits must be positive and finite")
    return limits

 
def prior_optimizer(model, cfg, lr):
    """Apply the same per-layer bounds to an unpacked LowRankPrior."""
    import torch

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    limits = spectral_limits(cfg)
    if not limits:
        return optimizer
    matrices = [(param, limit) for name, param in model.named_parameters()
                for prefix, limit in limits.items()
                if name.startswith(prefix) and name.endswith(".weight") and param.ndim == 2]

    @torch.no_grad()
    def project(*_):
        for weight, limit in matrices:
            values = weight.detach().cpu()
            norm = torch.linalg.svdvals(values.double())[0]
            if norm > limit:
                weight.copy_(values / (norm / limit))

    project()
    optimizer.register_step_post_hook(project)
    return optimizer

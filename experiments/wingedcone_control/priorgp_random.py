"""Run the WingedCone controller with a saved PriorGP or Prior+PACOH model on a random reference."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.wingedcone_control import run


REFERENCE_AMPLITUDE_SUM_DEG = (50.0, 4.0, 5.0)


def random_reference(seed):
    """Random smooth multisine Euler-angle commands with analytic derivatives."""
    rng = np.random.default_rng(seed)
    frequencies = torch.tensor(rng.uniform(0.18, 0.65, (3, 4)))
    phases = torch.tensor(rng.uniform(-np.pi, np.pi, (3, 4)))
    amplitudes = torch.tensor(REFERENCE_AMPLITUDE_SUM_DEG, dtype=torch.float64)[:, None] / (4 * run.DEG)
    offset = torch.tensor([0.0, 1.8, 0.0]) / run.DEG

    def evaluate(t):
        angle = frequencies * t + phases
        return (
            offset + (amplitudes * angle.sin()).sum(dim=1),
            (amplitudes * frequencies * angle.cos()).sum(dim=1),
            -(amplitudes * frequencies.square() * angle.sin()).sum(dim=1),
        )

    return evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("priorgp", "pacoh"), default="priorgp")
    parser.add_argument("--seconds", type=float, default=100.0)
    parser.add_argument("--reference-seed", type=int, default=2026)
    parser.add_argument("--plant-seed", type=int, default=707)
    parser.add_argument("--checkpoint-dir", type=Path, default=(
        run.ROOT / "outputs/wingedcone_control"
        / "wingedcone_control_100s_500tasks_corrected_fair/models"
    ))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or round(args.seconds / run.DT) < 1:
        parser.error("--seconds must give at least one simulation step")

    mode = args.model
    checkpoint_prefix = "single_prior" if mode == "priorgp" else "pacoh"
    run.OUT = args.output_dir or (
        run.ROOT / "outputs/wingedcone_control"
        / f"{mode}_random_amp50_4_5_ref{args.reference_seed}_plant{args.plant_seed}_{args.seconds:g}s"
    )
    models = [
        run.load_prior_checkpoint(
            args.checkpoint_dir / f"{checkpoint_prefix}_axis_{axis}.pt", torch.device("cpu")
        )
        for axis in range(3)
    ]
    frame = run.simulate(
        mode, run.PACOHPredictor(models), args.seconds,
        seed=args.plant_seed, reference_fn=random_reference(args.reference_seed),
    )
    run.OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(run.OUT / f"{mode}_timeseries.csv", index=False)
    run.plot_states(frame, mode)
    summary = run.summarize(frame, mode)
    for axis in ("roll", "pitch", "yaw"):
        ref = frame[f"{axis}_ref_rad"]
        error = (frame[f"{axis}_rad"] - ref) * run.DEG
        rmse = float(np.sqrt(np.mean(error**2)))
        summary[f"{axis}_rmse_deg"] = rmse
        summary[f"{axis}_rmse_over_ref_std"] = rmse / (float(ref.std(ddof=0)) * run.DEG) if ref.std(ddof=0) > 0 else np.nan
    pd.DataFrame([summary]).to_csv(run.OUT / "summary.csv", index=False)
    (run.OUT / "protocol.json").write_text(json.dumps({
        "model": mode,
        "particles_per_axis": [model.cfg.n_particles for model in models],
        "checkpoint_dir": str(args.checkpoint_dir.resolve()),
        "reference_seed": args.reference_seed,
        "plant_seed": args.plant_seed,
        "seconds": len(frame) * run.DT,
        "dt_seconds": run.DT,
        "reference_amplitude_sum_deg": REFERENCE_AMPLITUDE_SUM_DEG,
        "reference_frequency_range_rad_s": [0.18, 0.65],
        "online_update": "recursive Bayesian coefficients after each control step",
        "local_model": "cal_fM_gM on nominal plus learned residual",
    }, indent=2), encoding="utf-8")
    print(pd.Series(summary).to_string())
    print(f"Outputs: {run.OUT}")


if __name__ == "__main__":
    main()

"""Summarize a completed WingedCone PriorGP tracking run."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=("priorgp", "pacoh"), default="priorgp")
    args = parser.parse_args()
    frame = pd.read_csv(args.output / f"{args.model}_timeseries.csv")
    t = frame["t"].to_numpy()
    dt = t[1] - t[0]
    if not np.isfinite(frame.select_dtypes(include="number")).all().all():
        raise ValueError("Non-finite simulation output")

    figure, panels = plt.subplots(3, 2, figsize=(11, 7), sharex=True, layout="constrained")
    rows = []
    for axis, (tracking, residual) in zip(("roll", "pitch", "yaw"), panels):
        reference = np.rad2deg(frame[f"{axis}_ref_rad"].to_numpy())
        actual = np.rad2deg(frame[f"{axis}_rad"].to_numpy())
        error = actual - reference
        tracking.plot(t, reference, color="0.25", linestyle="--", label="Reference")
        tracking.plot(t, actual, color="#0072B2", linewidth=1, label="Response")
        residual.plot(t, error, color="#D55E00", linewidth=1)
        residual.axhline(0, color="0.4", linewidth=0.6)
        for panel in (tracking, residual):
            panel.grid(alpha=0.25)
            panel.set_ylabel(f"{axis.capitalize()} (deg)")
            panel.set_xlim(0, t[-1] + dt)

        for interval, mask in (("full", t >= 0), ("after_2s", t >= 2)):
            e = error[mask]
            if not len(e):
                continue
            r = reference[mask]
            rmse = np.sqrt(np.mean(e**2))
            rows.append({
                "axis": axis,
                "interval": interval,
                "reference_min_deg": r.min(),
                "reference_max_deg": r.max(),
                "rmse_deg": rmse,
                "mae_deg": np.mean(np.abs(e)),
                "p95_abs_error_deg": np.quantile(np.abs(e), 0.95),
                "max_abs_error_deg": np.max(np.abs(e)),
                "rmse_over_reference_std": rmse / np.std(r) if np.std(r) else np.nan,
            })

    panels[0, 0].set_title("Reference and response")
    panels[0, 0].legend(loc="upper right", frameon=False)
    panels[0, 1].set_title("Tracking error (response minus reference)")
    for panel in panels[-1]:
        panel.set_xlabel("Time (s)")
    method = "PriorGP" if args.model == "priorgp" else "Prior+PACOH"
    figure.suptitle(f"WingedCone | {method} closed-loop attitude tracking")
    for extension in ("png", "pdf"):
        figure.savefig(args.output / f"tracking_and_errors.{extension}", dpi=200)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(args.output / "tracking_metrics.csv", index=False)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()

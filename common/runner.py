"""Shared configuration, dispatch, and reproducibility records."""

import argparse
import importlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]


def json_value(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    return str(value)


def main(experiment=None, argv=None, parameter_overrides=None, evaluation_overrides=None):
    from methods.pacoh_svgd.spectral import add_spectral_args

    parser = argparse.ArgumentParser()
    add_spectral_args(parser, overrides_only=True)
    if experiment is None:
        parser.add_argument(
            "--experiment", required=True, choices=["prior_learning", "prior_epistemic"]
        )
    parser.add_argument("--method")
    parser.add_argument("--config", default="wingrock")
    parser.add_argument(
        "--action",
        choices=["config", "data", "train", "predict", "plot", "epistemic", "all"],
        default="config",
    )
    parser.add_argument("--run-id", default="default")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args(argv)
    experiment = experiment or args.experiment
    if not args.run_id or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        for c in args.run_id
    ):
        parser.error("Invalid run-id")
    exp = ROOT / "experiments" / experiment
    registry = json.loads((exp / "experiment.json").read_text(encoding="utf-8"))
    method = args.method or registry["default_method"]
    if method not in registry["methods"]:
        parser.error(f"Unregistered method: {method}")
    conf = Path(args.config)
    if conf.suffix != ".json":
        conf = exp / "configs" / (args.config + ".json")
    conf = conf.resolve()
    settings = json.loads(conf.read_text(encoding="utf-8"))
    os.environ.setdefault("MPLBACKEND", "Agg")
    api = importlib.import_module(registry["methods"][method])
    cfg = api.build_config()
    # run.py 中的显式设置覆盖 JSON；未设置的值继续使用 JSON / 方法默认值。
    parameters = dict(settings.get("parameters", {}))
    parameters.update(parameter_overrides or {})
    for option in ("spectral", "mean_limit", "feature_limit"):
        if hasattr(args, option):
            parameters[option] = getattr(args, option)
    for key, value in parameters.items():
        if not hasattr(cfg, key):
            raise ValueError(f"Unknown method parameter: {key}")
        old = getattr(cfg, key)
        if hasattr(old, "detach"):
            import torch

            value = torch.as_tensor(value, dtype=old.dtype).reshape(old.shape)
        setattr(cfg, key, value)
    from models.registry import get_model

    model = get_model(settings["dynamics"])
    out = ROOT / "outputs" / experiment / settings["dynamics"] / method / args.run_id
    cfg.dataset_path = str(args.dataset.resolve() if args.dataset else out / "dataset.pkl")
    cfg.log_path = str(args.checkpoint.resolve() if args.checkpoint else out / "log.pkl")
    cfg.pretrain_log_path = str(out / "pretrain_log.pkl")
    cfg.pics_path = str(out / "figures") + os.sep
    evaluation = dict(trajectory_id=4, identify_start=0.0, identify_end=1.0, n_samples=1000)
    evaluation_settings = dict(settings.get("evaluation", {}))
    evaluation_settings.update(evaluation_overrides or {})
    unknown = evaluation_settings.keys() - evaluation.keys()
    if unknown:
        raise ValueError(f"Unknown evaluation options: {unknown}")
    evaluation.update(evaluation_settings)
    for key, value in evaluation.items():
        setattr(cfg, key, value)
    if not 0 <= cfg.identify_start < cfg.identify_end:
        raise ValueError("Invalid identification interval")
    resolved = dict(
        experiment=experiment, method=method, dynamics=settings["dynamics"], parameters=vars(cfg)
    )
    if args.action == "config":
        print(json.dumps(resolved, ensure_ascii=False, indent=2, default=json_value))
        return
    actions = ["data", "train", "predict"] if args.action == "all" else [args.action]
    if "data" in actions and Path(cfg.dataset_path).exists():
        raise FileExistsError(cfg.dataset_path)
    if "train" in actions and (Path(cfg.log_path).exists() or Path(cfg.pretrain_log_path).exists()):
        raise FileExistsError(cfg.log_path)
    out.mkdir(parents=True, exist_ok=True)
    Path(cfg.pics_path).mkdir(exist_ok=True)
    import random
    import numpy as np
    import torch

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
    record = out / f"run_{stamp}_{args.action}.json"
    resolved.update(
        status="running",
        python=sys.version,
        platform=platform.platform(),
        torch=torch.__version__,
        numpy=np.__version__,
        command=sys.argv,
        config_file=str(conf),
    )

    def save_record():
        record.write_text(
            json.dumps(resolved, ensure_ascii=False, indent=2, default=json_value), encoding="utf-8"
        )

    save_record()
    try:
        resolved["timings_seconds"] = {}
        for action in actions:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            action_started = time.perf_counter()
            if action == "data":
                Path(cfg.dataset_path).parent.mkdir(parents=True, exist_ok=True)
                model.generate(cfg, method)
            else:
                if not Path(cfg.dataset_path).is_file():
                    raise FileNotFoundError("Generate data first: " + cfg.dataset_path)
                if action != "train" and not Path(cfg.log_path).is_file():
                    raise FileNotFoundError("Train first or provide --checkpoint: " + cfg.log_path)
                if action == "train":
                    Path(cfg.log_path).parent.mkdir(parents=True, exist_ok=True)
                    api.train(cfg)
                elif action in ("predict", "epistemic"):
                    if not hasattr(api, action):
                        raise NotImplementedError(f"{method} does not implement {action}")
                    import pickle

                    with torch.no_grad():
                        result = getattr(api, action)(cfg)
                    with (out / (action + ".pkl")).open("wb") as stream:
                        pickle.dump(result, stream)
                elif action == "plot":
                    import matplotlib.pyplot as plt

                    with torch.no_grad():
                        api.plot(cfg)
                    for number in plt.get_fignums():
                        plt.figure(number).savefig(
                            out / "figures" / f"figure_{number:02d}.png",
                            dpi=180,
                            bbox_inches="tight",
                        )
                    plt.close("all")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            resolved["timings_seconds"][action] = time.perf_counter() - action_started
            save_record()
        resolved["status"] = "complete"
    except Exception as exc:
        resolved.update(status="failed", error=repr(exc))
        raise
    finally:
        save_record()
    print(f"Artifacts: {out}")


def run_from_settings(
    *,
    experiment,
    method,
    config,
    actions,
    run_id,
    parameters=None,
    evaluation=None,
    dataset=None,
    checkpoint=None,
):
    """执行各 run.py 的本地设置，复用 main 的校验、输出目录及计时逻辑。

    此函数只在入口未收到命令行参数时调用。命令行方式仍完全按原有
    CLI + JSON 规则运行，避免切换方法时混入入口文件的专用参数。
    """
    if isinstance(actions, str):
        actions = [actions]
    actions = list(actions)
    allowed = {"config", "data", "train", "predict", "epistemic", "plot", "all"}
    if not actions or any(action not in allowed for action in actions):
        raise ValueError(f"Invalid ACTIONS: {actions}; choose from {sorted(allowed)}")
    # config 只预览，不应与实际执行混合，防止误以为整个列表只会预览。
    if "config" in actions and len(actions) != 1:
        raise ValueError('Use ACTIONS=["config"] alone for preview')
    expanded = [
        step
        for action in actions
        for step in (["data", "train", "predict"] if action == "all" else [action])
    ]
    if len(expanded) != len(set(expanded)):
        raise ValueError(
            "ACTIONS contains duplicate steps; all already includes data/train/predict"
        )
    for action in actions:
        argv = ["--method", method, "--config", str(config), "--action", action, "--run-id", run_id]
        if dataset is not None:
            argv.extend(["--dataset", str(dataset)])
        if checkpoint is not None:
            argv.extend(["--checkpoint", str(checkpoint)])
        main(
            experiment=experiment,
            argv=argv,
            parameter_overrides=parameters,
            evaluation_overrides=evaluation,
        )

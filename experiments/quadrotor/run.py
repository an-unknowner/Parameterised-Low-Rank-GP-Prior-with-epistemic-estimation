import argparse
from functools import partial
from methods.pacoh_svgd.spectral import add_spectral_args, spectral_limits
import json
import os
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.wingedcone_control import run as wing
from .benchmark.datasets.quadrotor.multi_wind_261209.scripts.resample_20hz import (
    NAMES, read_file, resample, training_pairs,
)

HERE = Path(__file__).resolve().parent
PWM_LAGS = 3
GAP_SECONDS = 5
RANK = int(os.getenv('QUAD_RANK', '4'))
PARTICLES = 10
MODEL_OPTIONS = dict(prior_mlp_width=(40, 50, 40, 30), prior_mlp_layers=4,
                     pacoh_initial_covariance_shift=0.5, pacoh_covariance_shift=0.0,
                     pacoh_use_hyperprior=False)
SPECTRAL = os.getenv('QUAD_SN2') == '1'
if SPECTRAL:
    MODEL_OPTIONS['spectral_limit'] = 2.0
RATE_NAMES = ['angular_velocity_' + axis for axis in 'xyz']
INPUT_NAMES = NAMES[:12] + RATE_NAMES + NAMES[12:] + [f'{name}_lag{lag}' for lag in range(1, PWM_LAGS + 1)
                       for name in NAMES[-4:]]


def experiment_args():
    parser = argparse.ArgumentParser()
    add_spectral_args(parser, enabled=SPECTRAL)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('steps must be positive')
    spectral_limits(args)
    return args


def output_dir(steps=2000, args=None):
    suffix = '_sn2' if SPECTRAL else ''
    if args is not None:
        suffix = ''
        if args.spectral:
            suffix = ('_sn2' if args.mean_limit == args.feature_limit == 2
                      else f'_sn_m{args.mean_limit:g}_f{args.feature_limit:g}')
    return HERE / 'outputs' / (f'rates_pwm{PWM_LAGS}_gap{GAP_SECONDS}_mlp40x50x40x30_init05I_nohyper_'
                               f'p{PARTICLES}_rank{RANK}_steps{steps}' + suffix)


def quad_config(*args, options=MODEL_OPTIONS, **kwargs):
    cfg = wing.pacoh_configuration(*args, **kwargs)
    vars(cfg).update(options, dz=RANK)
    return cfg


def split_masks(record, state):
    valid = record['good'] & record['complete']
    if state == 7:
        return {'ood': valid}
    times = record['t']
    start, stop = times[valid][[0, -1]]
    first, second = start + np.array([0.6, 0.8]) * (stop - start)
    return {
        'train': valid & (times < first - GAP_SECONDS),
        'validation': valid & (times >= first + GAP_SECONDS) & (times < second - GAP_SECONDS),
        'test': valid & (times >= second + GAP_SECONDS),
    }


def pwm_pairs(frames, label):
    windows, targets = training_pairs(frames, split=label, history=PWM_LAGS + 1)
    history = windows.reshape(len(windows), PWM_LAGS + 1, len(NAMES))
    past_pwm = history[:, 1:, -4:].reshape(len(windows), PWM_LAGS * 4)
    return np.column_stack((history[:, 0, :12], targets[:, 3:], history[:, 0, 12:], past_pwm)), targets[:, :3]


def load_tasks():
    tasks = {}
    for state in range(8):
        path = HERE / 'data' / f'rand_step_state{state}.csv'
        record = read_file(path)
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rates = np.array([[float(row.get(key) or np.nan) for key in RATE_NAMES]
                              for row in csv.DictReader(stream)])
        record['good'] &= np.isfinite(rates).all(axis=1)
        record['y'] = np.column_stack((record['y'], rates))
        for split, mask in split_masks(record, state).items():
            frames = resample(dict(record, good=mask), tv=True, method='linear')
            inputs, targets = pwm_pairs(frames, 'tv_test')
            if not len(inputs) or inputs.shape[1] != 31 or targets.shape != (len(inputs), 3):
                raise ValueError((state, split, inputs.shape, targets.shape))
            tasks[state, split] = inputs, targets
    return tasks


def balanced(tasks, split):
    pairs = [tasks[state, split] for state in range(7)]
    count = min(len(inputs) for inputs, _ in pairs)
    return tuple(np.stack([array[np.linspace(0, len(array)-1, count, dtype=int)]
                           for array in arrays]) for arrays in zip(*pairs))


@torch.no_grad()
def evaluate(model, tasks, axis, method, device):
    for (state, split), (inputs, targets) in tasks.items():
        if split == 'train':
            continue
        query = torch.as_tensor(inputs, dtype=torch.float32, device=device)
        prediction = model.predict(query[None])['mean'].cpu().numpy().reshape(-1)
        error = prediction - targets[:, axis]
        if not np.isfinite(error).all():
            raise FloatingPointError((method, axis, state, split))
        yield dict(method=method, axis='xyz'[axis], state=state, split=split,
                   count=len(error), rmse=np.sqrt(np.mean(error**2)),
                   mae=np.mean(np.abs(error)))


def main():
    args = experiment_args()
    settings = dict(MODEL_OPTIONS, spectral=args.spectral, mean_limit=args.mean_limit,
                    feature_limit=args.feature_limit)
    settings.pop('spectral_limit', None)
    if args.spectral and args.mean_limit == args.feature_limit:
        settings['spectral_limit'] = args.mean_limit
    device = torch.device(args.device)
    tasks = load_tasks()
    train_x, train_y = balanced(tasks, 'train')
    valid_x, valid_y = balanced(tasks, 'validation')
    noise = 0.08 * train_y.std(axis=(0, 1))
    output = output_dir(args.steps, args)
    model_dir = output / 'models'
    model_dir.mkdir(parents=True, exist_ok=True)
    config = dict(**settings, gap_seconds_per_side=GAP_SECONDS,
                  inputs=INPUT_NAMES, targets=['acceleration_world_'+axis for axis in 'xyz'],
                  rank=RANK, history=1, pwm_lags=PWM_LAGS, hz=20, noise=noise.tolist(), steps=args.steps,
                  train_shape=train_x.shape, validation_shape=valid_x.shape,
                  evaluation='zero-shot', particles=PARTICLES, device=str(device))
    (output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf8')
    print(config, flush=True)
    rows = []
    for method, trainer, options in [('PriorGP', wing.train_single_prior_axis, {}),
                                     ('PACOH', wing.train_pacoh_axis, {'particles': PARTICLES})]:
        for axis in range(3):
            model = trainer(axis, train_x, train_y, float(noise[axis]), device, args.steps,
                            validation_x=valid_x, validation_y=valid_y, task_batch_size=0,
                            force=True, config_factory=partial(quad_config, options=settings),
                            model_dir=model_dir, **options)
            rows.extend(evaluate(model, tasks, axis, method, device))
            print(method, 'xyz'[axis], rows[-1], flush=True)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / 'metrics.csv', index=False)
    summary = metrics.groupby(['split', 'method', 'axis']).rmse.mean().unstack()
    summary.to_csv(output / 'mean_rmse.csv')
    print(summary)


if __name__ == '__main__':
    main()

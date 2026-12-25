import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr
from .run import RANK, load_tasks, output_dir, wing, experiment_args
import matplotlib.pyplot as plt


def bounds(means, std):
    lower = np.min(means - 8 * std, axis=0, keepdims=True)
    upper = np.max(means + 8 * std, axis=0, keepdims=True)
    probability = np.array([[0.025], [0.975]])
    for _ in range(36):
        midpoint = (lower + upper) / 2
        below = ndtr((midpoint[:, None, :] - means) / std).mean(1) < probability
        lower = np.where(below, midpoint, lower)
        upper = np.where(below, upper, midpoint)
    return (lower + upper) / 2


def past_sum(values):
    return torch.cat((torch.zeros_like(values[:, :1]), values[:, :-1].cumsum(1)), 1)


@torch.no_grad()
def predict(model, inputs, targets):
    device = model.particles.device
    query = torch.as_tensor(inputs, device=device, dtype=torch.float32)
    labels = torch.as_tensor(targets[:, None], device=device, dtype=torch.float32)
    mean, features = model.outputs((query - model.x_center) / model.x_scale)
    features = features.double()
    residual = ((labels - model.y_center) / model.y_scale).double() - mean.double()
    precision = past_sum(features.unsqueeze(-1) * features.unsqueeze(-2))
    precision += torch.eye(features.size(-1), device=device) * model.noise.double().square()
    rhs = past_sum(features * residual)
    chol = torch.linalg.cholesky(precision)
    weights = torch.cholesky_solve(rhs.unsqueeze(-1), chol)
    solved = torch.cholesky_solve(features.unsqueeze(-1), chol).squeeze(-1)
    variance = (features * solved).sum(-1).clamp_min(0) * model.noise.double().square()
    updated = mean.double() + features.unsqueeze(-2).matmul(weights).squeeze(-1)
    prior = mean.double().mean(0) * model.y_scale + model.y_center
    means = (updated * model.y_scale + model.y_center).squeeze(-1)
    online = means.mean(0)
    std = (variance + model.noise.double().square()).sqrt() * model.y_scale
    observation_var = std.square().mean(0) + means.var(0, unbiased=False)
    if len(query) > 1000:
        estimator = model.new_recursive_estimator()
        for index in (0, 1, 50, 500):
            if index:
                estimator.update(query[previous:index], labels[previous:index])
            check = estimator.predict(query[index:index+1])
            for key, expected in [('mean', online), ('observation_var', observation_var)]:
                torch.testing.assert_close(check[key].squeeze(), expected[index], atol=1e-5, rtol=1e-4)
            previous = index
    limits = bounds(means.cpu().numpy(), std.cpu().numpy())
    return prior.cpu().numpy().ravel(), online.cpu().numpy(), *limits


def plot_predictions(data, output, start, stop, tag):
    fig, panels = plt.subplots(3, 2, figsize=(15, 9), sharex=True, sharey='row')
    fig.subplots_adjust(left=.07, right=.98, top=.84, bottom=.08, hspace=.32, wspace=.08)
    fig.text(.07, .94, f'State 7   /   Rank {RANK}     Online acceleration prediction',
             fontsize=19, weight='bold', color='#183550')
    for row, axis in enumerate('xyz'):
        for col, method in enumerate(['PriorGP', 'PACOH']):
            panel = panels[row, col]
            part = data[(data.state == 7) & (data.axis == axis) & (data.method == method)]
            time = part.frame.to_numpy() / 20
            color = ['#b85316', '#006990'][col]
            panel.fill_between(time, part.lower.to_numpy(), part.upper.to_numpy(),
                               color='#70bdb1', alpha=.4, label='95% prediction interval')
            panel.plot(time, part.truth, color='#505968', lw=.8, label='Measured')
            panel.plot(time, part.online, color=color, lw=1.2, label='Online mean')
            for limit in [part.lower, part.upper]:
                panel.plot(time, limit, color='#268275', lw=.5, alpha=.8)
            coverage = part.truth.between(part.lower, part.upper).mean()
            rmse = np.sqrt(np.mean((part.truth - part.online)**2))
            panel.set_title(f'{method}   |   Full RMSE {rmse:.3f}   |   Full coverage {coverage:.1%}', loc='left')
            panel.set_xlim(start, stop)
            if col == 0:
                panel.set_ylabel(f'{axis.upper()} (m/s²)')
            if row == 2:
                panel.set_xlabel('Time (s)')
    fig.legend(*panels[0, 0].get_legend_handles_labels(), loc='upper right',
               bbox_to_anchor=(.98,.98), ncol=3, frameon=False)
    for extension in ('png', 'pdf'):
        fig.savefig(output / f'state7_{tag}.{extension}', dpi=160)
    plt.close(fig)


GRID = np.r_[0., np.logspace(-8, 2, 21)]


@torch.no_grad()
def filter_grid(model, inputs, truth, grid):
    query = torch.as_tensor(inputs, device=model.particles.device, dtype=torch.float32)
    mean, features = model.outputs((query - model.x_center) / model.x_scale)
    mean = mean.squeeze(-1).double().cpu().numpy()
    features = features.double().cpu().numpy()
    scale, center = model.y_scale.item(), model.y_center.item()
    noise = model.noise.item() ** 2
    rank = features.shape[-1]
    weights = np.zeros((len(grid), len(mean), rank))
    cov = np.broadcast_to(np.eye(rank), (*weights.shape, rank)).copy()
    process = np.asarray(grid)[:, None, None, None] * np.eye(rank)
    predictions = np.empty((*weights.shape[:2], len(truth)))
    deviations = np.empty_like(predictions)
    for index, feature in enumerate(features.transpose(1, 0, 2)):
        cross = (cov @ feature[..., None])[..., 0]
        variance = noise + np.sum(feature * cross, axis=-1)
        estimate = mean[:, index] + np.sum(feature * weights, axis=-1)
        predictions[..., index] = estimate * scale + center
        deviations[..., index] = np.sqrt(variance) * scale
        innovation = (truth[index] - center) / scale - estimate
        gain = cross / variance[..., None]
        weights += gain * innovation[..., None]
        cov -= gain[..., :, None] * cross[..., None, :]
        cov = (cov + cov.swapaxes(-1, -2)) * 0.5 + process
    if not np.isfinite(predictions).all() or not np.isfinite(deviations).all():
        raise FloatingPointError('Invalid recursive prediction')
    return predictions, deviations


def tune(model, tasks, axis, method, name, scores):
    errors = []
    for state in range(7):
        inputs, targets = tasks[state, 'validation']
        truth = targets[:, axis]
        means, _ = filter_grid(model, inputs, truth, GRID)
        errors.append(np.sqrt(np.mean((means.mean(1) - truth)**2, axis=1)))
    average = np.mean(errors, axis=0)
    best = int(average.argmin())
    scores.extend(dict(method=method, axis=name, q=value, validation_rmse=average[index],
                       selected=index == best) for index, value in enumerate(GRID))
    return GRID[best]


def main():
    args = experiment_args()
    tasks = load_tasks()
    base = output_dir(args.steps, args)
    output = base / 'process_q'
    output.mkdir(exist_ok=True)
    scores = []
    device = torch.device(args.device)
    rows, curves = [], []
    for method, prefix in [('PriorGP', 'single_prior'), ('PACOH', 'pacoh')]:
        for axis, name in enumerate('xyz'):
            path = base / 'models' / f'{prefix}_axis_{axis}.pt'
            model = wing.load_prior_checkpoint(path, device)
            selected = tune(model, tasks, axis, method, name, scores)
            for (state, split), (inputs, targets) in tasks.items():
                if split not in ('test', 'ood'):
                    continue
                truth = targets[:, axis]
                means, deviations = filter_grid(model, inputs, truth, [0., selected])
                prior, reference, low, high = predict(model, inputs, truth)
                baseline, online = means.mean(1)
                np.testing.assert_allclose(baseline, reference, atol=2e-4, rtol=1e-4)
                np.testing.assert_allclose(bounds(means[0], deviations[0]), [low, high],
                                           atol=2e-4, rtol=1e-4)
                lower, upper = bounds(means[1], deviations[1])
                curves.append(pd.DataFrame(dict(method=method, axis=name, state=state,
                    frame=np.arange(len(truth)), truth=truth, prior=prior, online=online,
                    lower=lower, upper=upper, q=selected, baseline=baseline)))
                for window, section in [('all', slice(None)), ('first100', slice(100)),
                                        ('after100', slice(100, None))]:
                    error = (online - truth)[section]
                    rows.append(dict(method=method, axis=name, state=state, split=split,
                        window=window, q=selected,
                        baseline_rmse=np.sqrt(np.mean((baseline-truth)[section]**2)),
                        coverage=((truth >= lower) & (truth <= upper))[section].mean(),
                        prior=np.sqrt(np.mean((prior-truth)[section]**2)),
                        rmse=np.sqrt(np.mean(error**2)), mae=np.abs(error).mean()))
    pd.DataFrame(scores).to_csv(output / 'validation_grid.csv', index=False)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / 'online_metrics.csv', index=False)
    data = pd.concat(curves, ignore_index=True)
    data.to_csv(output / 'online_predictions.csv', index=False)
    plot_predictions(data, output, 0, data[data.state == 7].frame.max()/20, 'full')
    plot_predictions(data, output, 40, 55, 'zoom')
    print(metrics.groupby(['split','window','method','axis']).rmse.mean().unstack().to_string())


if __name__ == '__main__':
    main()

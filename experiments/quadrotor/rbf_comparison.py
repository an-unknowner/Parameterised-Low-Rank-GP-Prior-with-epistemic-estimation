"""Online RBF GP and spectral clipping comparison, Rank 6 quadrotor."""
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist

from .run import HERE, balanced, load_tasks, wing
from .online import filter_grid

BASE = HERE / "outputs/rates_pwm3_gap5_mlp40x50x40x30_init05I_nohyper_p10_rank6_steps2000"
OUT = HERE / "outputs/rank6_rbf"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def fit(distances, labels):
    # Each trajectory is an independent GP draw with shared hyperparameters.
    y = torch.as_tensor(labels, dtype=torch.float64, device=DEVICE).unsqueeze(-1)

    def objective(log_params):
        params = torch.tensor(log_params, device=DEVICE, requires_grad=True)
        amp, length, noise = params.exp()
        kernel = amp.square() * torch.exp(-.5 * distances / length.square())
        covariance = kernel + (noise.square()+1e-8)*torch.eye(y.size(1), device=DEVICE, dtype=y.dtype)
        lower = torch.linalg.cholesky(covariance)
        residual = torch.linalg.solve_triangular(lower, y, upper=False)
        loss = (lower.diagonal(dim1=-2, dim2=-1).log().sum()+.5*residual.square().sum())/y.numel()
        loss.backward()
        return loss.item(), params.grad.cpu().numpy()

    solutions = []
    for start in ([1., 6., .2], [1., 2., .7], [2., 15., .5]):
        result = minimize(objective, np.log(start), jac=True, method="L-BFGS-B",
                          bounds=np.log([[.01,100],[.1,1000],[.001,3]]))
        if result.success:
            solutions.append(result)
    if not solutions:
        raise RuntimeError("RBF marginal likelihood optimization failed")
    best = min(solutions,key=lambda solution: solution.fun)
    print("Training losses", [round(sol.fun,6) for sol in solutions], flush=True)
    return np.exp(best.x)


def online_rbf(x, y, params):
    amp, length, noise = params
    kernel = amp**2*np.exp(-.5*cdist(x,x,"sqeuclidean")/length**2)
    kernel.flat[::len(x)+1] += noise**2 + 1e-8
    lower = cholesky(kernel, lower=True)
    # Strictly lower part multiplies only innovations from earlier frames.
    innovations = solve_triangular(lower, y, lower=True)
    std = lower.diagonal().copy()
    np.fill_diagonal(lower, 0.)
    return lower @ innovations, std


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    tasks = load_tasks()
    x, y = balanced(tasks, "train")
    xm, xs = x.mean((0,1)), x.std((0,1)).clip(1e-8)
    ym, ys = y.mean((0,1)), y.std((0,1))
    train = torch.as_tensor((x-xm)/xs, dtype=torch.float64, device=DEVICE)
    distances = torch.cdist(train,train).square()
    params = []
    for j in range(3):
        params.append(fit(distances, (y[:,:,j]-ym[j])/ys[j]))
        print("xyz"[j],params[-1],flush=True)
    np.savez(OUT/"training.npz",params=params,xm=xm,xs=xs,ym=ym,ys=ys)
    evaluate(tasks, params, xm, xs, ym, ys)


def evaluate(tasks, params, xm, xs, ym, ys):
    rows, forecasts = [], []
    original_q = {}
    levels = np.linspace(0,1,20)
    central = np.arange(1,20)/20

    def record(method, axis, state, truth, means, std):
        assert np.isfinite(means).all() and (std>0).all()
        pit = ndtr((truth-means)/std).mean(0)
        prediction = means.mean(0)
        ce = abs((pit[:,None]<=levels).mean(0)-levels).mean()
        coverage = (abs(2*pit[:,None]-1)<=central).mean(0)
        error = np.sqrt(np.mean((truth-prediction)**2))
        rows.append(dict(method=method,axis=axis,state=state,split="ood" if state==7 else "test",
                         rmse=error,CE=ce,central_CE=abs(coverage-central).mean(),
                         coverage95=coverage[-1]))
        if method=="RBFGP":
            forecasts.append(pd.DataFrame(dict(axis=axis,state=state,frame=np.arange(len(truth)),
                                               truth=truth,mean=prediction,std=std[0],pit=pit)))

    tests = [tasks[s,"ood" if s==7 else "test"] for s in range(8)]
    for state,(x,y) in enumerate(tests):
        for j,axis in enumerate("xyz"):
            mean,sd = online_rbf((x-xm)/xs,(y[:,j]-ym[j])/ys[j],params[j])
            record("RBFGP",axis,state,y[:,j],mean[None]*ys[j]+ym[j],sd[None]*ys[j])
    pd.concat(forecasts).to_csv(OUT/"rbf_online.csv",index=False)
    for group,suffix in [("A",""),("B","_sn2"),("D","_sn_m4_f2")]:
        folder = BASE.with_name(BASE.name+suffix)
        saved = pd.read_csv(folder/"process_q/online_predictions.csv").set_index(["method","axis","state","frame"]).sort_index()
        for method,prefix in [("PriorGP","single_prior"),("PACOH","pacoh")]:
            for j,axis in enumerate("xyz"):
                model = wing.load_prior_checkpoint(folder/"models"/f"{prefix}_axis_{j}.pt",torch.device("cpu"))
                q = saved.loc[(method,axis),"q"].unique().item()
                if group=="A":
                    original_q[method,axis] = q
                for state,(x,y) in enumerate(tests):
                    ref = saved.loc[(method,axis,state)]
                    np.testing.assert_allclose(ref.truth,y[:,j])
                    means,sd = filter_grid(model,x,y[:,j],[q,original_q[method,axis]])
                    np.testing.assert_allclose(means[0].mean(0),ref.online,atol=2e-4,rtol=1e-4)
                    record(method+group,axis,state,y[:,j],means[0],sd[0])
                    if group!="A":
                        record(method+group+"_fixed",axis,state,y[:,j],means[1],sd[1])
    result = pd.DataFrame(rows)
    result.to_csv(OUT/"metrics.csv",index=False)
    print(result.groupby(["split","method"])[["rmse","CE","central_CE","coverage95"]].mean().round(6).to_string())


if __name__ == "__main__":
    main()

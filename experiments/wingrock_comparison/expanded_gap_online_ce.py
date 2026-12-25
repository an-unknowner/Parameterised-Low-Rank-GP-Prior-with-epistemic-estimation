"""Compare causal PIT calibration and particle errors on held-out trajectories."""
from scipy.special import ndtr
from scipy.stats import t

from expanded_gap_evaluate import BINS, GROUPS, MIN_VISITS, WINDOW, ribbon
from expanded_gap_train import OUT, SEEDS
from expanded_region_curves import get_model, inside
from data_coverage import np, pd, plt, torch, training
from evaluation import Q


@torch.inference_mode()
def predict(path, data, particles, *, mixing=None, horizon=1):
    """Predict with data strictly before each forecast origin.

    For horizon > 1, means and truth have a final lead-time axis, and
    only complete windows are returned. PIT uses the first lead.
    """
    model,(xc,xs,yc,ys,sd)=get_model(path,particles)
    x=(torch.as_tensor(data["x"],dtype=torch.float32)-xc)/xs
    pred=model.outputs(x) if particles else tuple(v.unsqueeze(0) for v in model(x))
    offset,features=(v.double().numpy() for v in pred)
    offset=offset[...,0]
    noise=float(sd)**2
    obs=(data["yn"][...,0].astype(float)-float(yc))/float(ys)
    truth=data["y"][...,0]
    rank=features.shape[-1]
    weights=np.zeros(features.shape[:2]+(rank,))
    cov=np.broadcast_to(np.eye(rank),weights.shape+(rank,)).copy()
    if not 1 <= horizon <= obs.shape[1]:
        raise ValueError("horizon must fit inside the trajectory")
    origins = obs.shape[1] - horizon + 1
    pit = np.empty((obs.shape[0], origins))
    means = np.empty((1 if mixing is not None else len(offset), *pit.shape, horizon))
    for i in range(origins):
        f=features[:,:,i]
        cf=(cov@f[...,None])[...,0]
        var=np.maximum((f*cf).sum(-1),0)+noise
        mean=offset[:,:,i]+(f*weights).sum(-1)
        residual=obs[:,i]-mean
        component_pit = ndtr(residual / np.sqrt(var))
        if horizon == 1:
            window_mean = mean[..., None]
        else:
            window = slice(i, i + horizon)
            window_mean = offset[:, :, window] + np.einsum(
                "kthr,ktr->kth", features[:, :, window], weights
            )
        physical_mean = window_mean * float(ys) + float(yc)
        if mixing is None:
            pit[:, i] = component_pit.mean(0)
            means[:, :, i, :] = physical_mean
        else:
            probabilities = mixing.probabilities
            pit[:, i] = (probabilities * component_pit).sum(0)
            means[0, :, i, :] = (probabilities[..., None] * physical_mean).sum(0)
            mixing.update(residual, var)
        gain=cf/var[...,None]
        weights+=gain*residual[...,None]
        cov-=gain[..., :,None]*cf[...,None,:]
        cov=(cov+cov.swapaxes(-1,-2))/2
    if horizon == 1:
        return pit, means[..., 0], truth
    return pit, means, np.lib.stride_tricks.sliding_window_view(truth, horizon, axis=1)


def main():
    with training.DATASET.open("rb") as f:
        test=training.load_legacy(f,"full_bayesian")["test"]
    test={k:test[k][:,:WINDOW] for k in ("x","yn","y")}
    high=inside(test["x"]).sum(1)>=MIN_VISITS
    rows=[]
    for seed in SEEDS:
        for condition in ("normal","gap"):
            for method,particles in (("PACOH-GP",10),("Prior GP",0)):
                folder=OUT if particles else OUT/"prior_gp"
                pit,means,truth=predict(folder/f"{condition}_{seed}.pt",test,particles)
                for group,mask in zip(GROUPS,(high,~high)):
                    for a,b in ((10,250),*BINS):
                        u=np.clip(pit[mask,a:b],np.nextafter(0.,1.),np.nextafter(1.,0.))
                        ce=np.abs((u[...,None]<=Q).mean((0,1))-Q).mean()
                        errors=means[:,mask,a:b]-truth[mask,a:b]
                        mse=np.mean(errors.mean(0)**2)
                        member_mse=np.mean(errors**2,axis=(1,2))
                        spread=np.var(errors,axis=0).mean()
                        np.testing.assert_allclose(member_mse.mean()-spread,mse,atol=1e-12)
                        rows.append(dict(seed=seed,condition=condition,group=group,method=method,
                                         past_first=a,past_stop=b,CE=ce,RMSE=np.sqrt(mse),
                                         mean_particle_mse=member_mse.mean(),best_particle_mse=member_mse.min(),
                                         between_var=spread,PIT_below_05=(u<.05).mean(),PIT_above_95=(u>.95).mean()))
    frame=pd.DataFrame(rows)
    windows=frame[~((frame.past_first==10)&(frame.past_stop==250))]
    ref=pd.read_csv(OUT/"rmse_with_prior_gp.csv")
    keys=["seed","condition","group","method","past_first","past_stop"]
    check=windows.merge(ref[ref.split=="Meta-test"],on=keys,suffixes=("","_old"),validate="one_to_one")
    assert len(check)==len(windows)==240
    np.testing.assert_allclose(check.RMSE,check.RMSE_old,rtol=2e-4,atol=1e-8)
    frame.to_csv(OUT/"online_ce_by_seed.csv",index=False)
    whole=frame[(frame.past_first==10)&(frame.past_stop==250)]
    paired=whole.pivot(index=["seed","condition","group"],columns="method",values="CE")
    dif=(paired["PACOH-GP"]-paired["Prior GP"]).groupby(["condition","group"]).agg(["mean","std","count"])
    margin=t.ppf(.975,dif["count"]-1)*dif["std"]/np.sqrt(dif["count"])
    dif.assign(low=dif["mean"]-margin,high=dif["mean"]+margin).to_csv(OUT/"online_ce_paired.csv")
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True,layout="constrained")
    for i,condition in enumerate(("normal","gap")):
        for j,group in enumerate(GROUPS):
            ax=axes[i,j]
            for method,color in (("Prior GP","tab:blue"),("PACOH-GP","tab:orange")):
                sub=windows[(windows.condition==condition)&(windows.group==group)&(windows.method==method)]
                ribbon(ax,sub,"CE",method,color,"-")
            ax.set(title=f"{condition.capitalize()} coverage | {group}",xscale="log",
                   xticks=[a for a,b in BINS],xticklabels=[a for a,b in BINS])
            if j==0: ax.set_ylabel("Online calibration error")
            if i==1: ax.set_xlabel("Past observations at start of scoring window")
            ax.grid(alpha=.2)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=2,frameon=False)
    fig.savefig(OUT/"online_ce.png",dpi=200)
    plt.close(fig)
    from matplotlib.image import imread
    assert imread(OUT/"online_ce.png").ndim==3
    print(whole.groupby(["condition","group","method"])[["CE","RMSE","mean_particle_mse","best_particle_mse"]].mean().to_string())
    print(dif.assign(low=dif["mean"]-margin,high=dif["mean"]+margin).to_string())


if __name__=="__main__":
    main()

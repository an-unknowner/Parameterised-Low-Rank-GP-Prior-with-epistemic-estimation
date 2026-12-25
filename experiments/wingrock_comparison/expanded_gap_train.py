"""Generate and fit the equal-count intervention for expanded R."""
import json

from expanded_region_curves import inside
from equal_coverage_gap import (COUNT, SEEDS, BATCH, STEPS, simulate, gaussian_filter1d,
                                maximum_filter1d, rel_entr, fit, np, pd, torch, training)
from methods.full_bayesian.data import Data_Gen


DATA_SEED = 2026
OUT = training.OUT.parent / "expanded_coverage_gap_k10"


def generate(cfg):
    np.random.seed(DATA_SEED)
    generator = Data_Gen(cfg)
    tasks = [generator.collect_data(duration=cfg.train_time, amp=cfg.train_amp,
                                    std_a=cfg.std_a, max_step=cfg.max_step) for _ in range(COUNT)]
    return {key: np.stack([task[key] for task in tasks]) for key in ("x","y","yn","a","theta_d")}


def histogram(x):
    points = x[~inside(x)]
    counts, *_ = np.histogram2d(*points.T,bins=(np.linspace(-4,4,25),np.linspace(-10,10,25)))
    return counts/counts.sum()


def design(base,cfg):
    x = base["x"]
    baseline = int(inside(x).sum())
    # Advance and smooth intervention around the wider region's approach.
    approaches = (x[...,0]>=.24)&(x[...,1]>=-1.25)
    envelope = gaussian_filter1d(maximum_filter1d(approaches.astype(float),size=51,axis=1),
                                 sigma=9,axis=1)
    envelope = np.pad(envelope[:,18:],((0,0),(0,18)),mode="edge")
    nominal = histogram(x)
    stats = []
    best = None
    for amplitude in (.45,.65,.85,1.10):
        ref = np.clip(base["theta_d"]-amplitude*envelope,-cfg.train_amp,cfg.train_amp)
        x_new,y = map(np.stack,zip(*(simulate(r,a,cfg) for r,a in zip(ref,base["a"]))))
        m = inside(x_new)
        h = histogram(x_new)
        midpoint = (h+nominal)/2
        js = float((rel_entr(h,midpoint)+rel_entr(nominal,midpoint)).sum()/2)
        row = dict(shift=amplitude,R_points=int(m.sum()),R_trajectories=int(m.any(1).sum()),outside_JS=js)
        stats.append(row)
        print(row,flush=True)
        if m.sum()<=.20*baseline and (best is None or js<best[0]["outside_JS"]):
            best=(row,dict(x=x_new,y=y,yn=y+(base["yn"]-base["y"]),a=base["a"],theta_d=ref))
    if best is None:
        raise RuntimeError("None of the target shifts achieved the preset 80% reduction")
    selected,gap=best
    candidates=pd.DataFrame(stats).assign(selected=lambda frame:frame["shift"]==selected["shift"])
    candidates.to_csv(OUT/"reference_design.csv",index=False)
    print("Selected",selected,"normal R points",baseline,flush=True)
    return gap,selected


def main():
    OUT.mkdir(exist_ok=True)
    cfg=training.build_config()
    dataset=OUT/"paired_datasets.npz"
    if dataset.exists():
        with np.load(dataset) as f:
            data={group:{key:f[f"{group}_{key}"] for key in ("x","y","yn","a","theta_d")}
                  for group in ("normal","gap")}
    else:
        normal=generate(cfg)
        gap,selected=design(normal,cfg)
        data=dict(normal=normal,gap=gap)
        protocol=dict(dataset_seed=DATA_SEED,training_seeds=SEEDS,K=10,steps=STEPS,batch=BATCH,
                      tracks=COUNT,points=750,dt=cfg.dt,parameter_std=cfg.std_a,
                      noise_sd=float(cfg.stdM.item()),R="theta >= 0.4 and p >= -0.5",
                      selected=selected,normal_R_points=int(inside(normal["x"]).sum()),
                      normal_R_trajectories=int(inside(normal["x"]).any(1).sum()),
                      normalization="same normal-training statistics for paired fits")
        (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
        np.savez_compressed(dataset,**{f"{g}_{k}":v for g,d in data.items() for k,v in d.items()})
    normal,gap=(data[k] for k in ("normal","gap"))
    assert all(d["x"].shape==(100,750,2) for d in data.values())
    np.testing.assert_array_equal(normal["a"],gap["a"])
    np.testing.assert_allclose(normal["yn"]-normal["y"],gap["yn"]-gap["y"],atol=3e-6)
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        ids=torch.as_tensor(np.stack([rng.choice(COUNT,BATCH,replace=False) for _ in range(STEPS)]),
                            device=training.device)
        for group,train in data.items():
            path=OUT/f"{group}_{seed}.pt"
            if path.exists():
                continue
            print("TRAIN",group,seed,flush=True)
            model,stats=fit(train,COUNT,10,ids,float(cfg.stdM.item()),
                            normalization_data=normal,seed=seed)
            temporary=path.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(),normalization=stats),temporary)
            temporary.replace(path)
    assert len(list(OUT.glob("*.pt")))==2*len(SEEDS)


if __name__=="__main__":
    main()

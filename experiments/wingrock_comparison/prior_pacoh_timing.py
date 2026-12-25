"""Matched wall-clock benchmark for the Wingrock prior and PACOH-SVGD."""
import sys
import time
import json
from pathlib import Path
import pandas as pd
import torch
import numpy as np
import pickle

from common.serialization import load_legacy
ROOT=Path(__file__).resolve().parents[2]
DATASET=ROOT/'reference_sources/full_bayesian/data/dataset.pkl'
with DATASET.open('rb') as stream:
    data=load_legacy(stream,'full_bayesian')['train']
from methods.pacoh_svgd.adapter import build_config
from methods.pacoh_svgd.model import PACOH, LowRankPrior, low_rank_log_prob, svgd_direction

OUT=ROOT/'outputs/wingrock_comparison/prior_pacoh_timing'
OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1)
device='cuda' if torch.cuda.is_available() else 'cpu'
rows=[]
indices=np.random.default_rng(101).permutation(len(data['x']))
ids=np.linspace(0,149,32,dtype=int)
assert len(indices)>=500

def sync():
    if device=='cuda':
        torch.cuda.synchronize()

def trial(n,particles,repeat,steps=200,checkpoint=None,sample_ids=None,alternate=False):
    sample_ids=ids if sample_ids is None else sample_ids
    if alternate and particles:
        raise ValueError("Alternating updates apply to the single prior")
    torch.manual_seed(101)
    start=time.perf_counter()
    cfg=build_config()
    cfg.dx,cfg.dy,cfg.dz=2,1,4
    cfg.device,cfg.dropout=device,0
    cfg.flag_normalize=False
    cfg.stdM=torch.tensor([.01])
    cfg.task_objective='marginal_likelihood'
    x,y=(torch.as_tensor(data[k][indices[:n]][:,sample_ids],device=device,dtype=torch.float32) for k in ('x','yn'))
    x_center,x_scale=x.mean((0,1)),x.std((0,1)).clamp_min(1e-6)
    x=(x-x_center)/x_scale
    scale=y.std().clamp_min(1e-6)
    y_center=y.mean()
    y=(y-y_center)/scale
    cfg.stdM=cfg.stdM/scale.cpu()
    noise=cfg.stdM.to(device).reshape(())
    if particles:
        cfg.n_particles=particles
        model=PACOH(cfg)
        optimizer=torch.optim.Adam([model.particles],lr=.002)
    else:
        model=LowRankPrior(cfg).to(device)
        optimizer=torch.optim.Adam(model.parameters(),lr=.002)
        if alternate:
            groups=[list(model.mean.parameters()),list(model.ker.parameters())]
            optimizers=[torch.optim.Adam(group,lr=.002) for group in groups]
    sync()
    setup=time.perf_counter()-start
    start=time.perf_counter()
    blocks=[]
    for i in range(steps):
        if alternate:
            active=i%2
            for j,group in enumerate(groups):
                for param in group:
                    param.requires_grad_(j==active)
            optimizer=optimizers[active]
        optimizer.zero_grad(set_to_none=True)
        if particles:
            objective,task_score=model.log_target(x,y,n)
            score=torch.autograd.grad(objective.sum(), model.particles)[0]
            direction,_=svgd_direction(model.particles, score)
            model.particles.grad=-direction.detach()
        else:
            mean,features=model(x)
            task_score=low_rank_log_prob(y,mean,features,noise)
            (-task_score.mean()).backward()
            torch.nn.utils.clip_grad_norm_(groups[active] if alternate else model.parameters(),10)
        optimizer.step()
        if (i+1)%20==0:
            sync()
            blocks.append(time.perf_counter()-start)
            if checkpoint is not None:
                pause=time.perf_counter()
                checkpoint(i+1,model,blocks[-1],(x_center,x_scale,y_center,scale,noise))
                start+=time.perf_counter()-pause
    seconds=blocks[-1]
    if alternate:
        model.requires_grad_(True)
    assert torch.isfinite(task_score).all()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    rows.append(dict(tasks=n,particles=particles,repeat=repeat,steps=steps,points_per_task=len(sample_ids),
                     setup_seconds=setup,train_seconds=seconds,ms_per_step=seconds/steps*1000,
                     elapsed_at_each_20_steps=json.dumps(blocks),device=device,
                     update_schedule='mean / phi+P alternating' if alternate else 'joint'))
    print(rows[-1],flush=True)
    return model, (x_center,x_scale,y_center,scale,noise), x,y

def main():
    for repeat,order in enumerate([(0,2,10),(10,0,2),(2,10,0)],start=1):
        for particles in order:
            trial(40,particles,repeat)
    trial(500,0,1)
    runs=pd.DataFrame(rows)
    runs.to_csv(OUT/'runs.csv',index=False)
    summary=runs.groupby(['tasks','particles']).train_seconds.agg(['median','min','max','count'])
    summary.to_csv(OUT/'summary.csv')
    (OUT/'protocol.json').write_text(json.dumps(dict(seed=101,task_order=indices[:500].tolist(),sample_indices=ids.tolist(),
        steps=200,rank=4,lr=.002,network_dtype='float32',hardware=torch.cuda.get_device_name() if device=='cuda' else 'CPU',
        torch=torch.__version__,objective='marginal_likelihood',timing='synchronized wall clock, excludes setup/serialization'),indent=2))
    print(summary,flush=True)

if __name__=='__main__':
    main()


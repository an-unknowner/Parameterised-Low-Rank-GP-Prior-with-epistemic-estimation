"""Expanded state-domain uncertainty maps, with combined epistemic variance."""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from learner import Predict
import utils

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'res/epistemic_analysis/expanded'

@torch.no_grad()
def run():
    OUT.mkdir(parents=True,exist_ok=True)
    cfg=SimpleNamespace(log_path=str(ROOT/'data/log.pkl'),dataset_path=str(ROOT/'data/dataset.pkl'),device='cuda' if torch.cuda.is_available() else 'cpu')
    predictor=Predict(cfg)
    model=predictor.model
    X1,X2=np.meshgrid(np.linspace(-8,8,241),np.linspace(-20,20,241))
    states=np.column_stack([X1.ravel(),X2.ravel()])
    fields={key:[] for key in ('var_epi','var_alea','var_total')}
    for start in range(0,len(states),4096):
        # Identical random seed per chunk preserves the same parameter draws
        # across the entire state plane without retaining every draw globally.
        utils.set_seed(444)
        out=model.predict_gmm(states[start:start+4096],n_samples=1000,include_noise=False,return_full_cov=False)
        for key in fields:
            fields[key].append(out[key].cpu().numpy().ravel())
        del out
        print(f'Grid points: {min(start+4096,len(states))}/{len(states)}',flush=True)
    fields={key:np.concatenate(parts).reshape(X1.shape) for key,parts in fields.items()}
    epi,alea,total=(fields[key] for key in ('var_epi','var_alea','var_total'))
    assert all(np.isfinite(v).all() and (v>=0).all() for v in fields.values())
    np.testing.assert_allclose(total,epi+alea,rtol=2e-6,atol=2e-6)
    fraction=epi/np.maximum(total,1e-12)
    train=np.asarray(predictor.dataset['train']['x']).reshape(-1,2)
    points=train[::max(1,len(train)//5000)]
    trajectory=np.asarray(predictor.dataset['test']['x'][4])
    plt.rcParams.update({'font.size':11})
    def panel(fig,ax,values,title,ratio=False):
        im=ax.pcolormesh(X1,X2,values,shading='auto',cmap='viridis',rasterized=True,**({'vmin':0,'vmax':1} if ratio else {}))
        ax.scatter(points[:,0],points[:,1],s=1,c='white',alpha=.20,rasterized=True,label='Training states (subset)')
        ax.plot(trajectory[:,0],trajectory[:,1],color='#ff735a',lw=1.3,label='Test trajectory 4')
        ax.set(xlabel=r'Roll angle $\theta$ (deg)',ylabel=r'Roll rate $p$ (deg/s)',xlim=(-8,8),ylim=(-20,20),title=title)
        fig.colorbar(im,ax=ax,label='Fraction' if ratio else r'Variance $(\mathrm{deg}/\mathrm{s}^2)^2$',shrink=.88)
    fig,axs=plt.subplots(2,2,figsize=(13,10),constrained_layout=True)
    for ax,values,title,ratio in zip(axs.flat,[epi,alea,total,fraction],['Epistemic variance (mean + basis)','Aleatoric variance','Total predictive variance','Epistemic / total variance'],[False,False,False,True]):
        panel(fig,ax,values,title,ratio)
    axs[0,0].legend(loc='upper left',fontsize=8)
    fig.suptitle('Expanded state domain | 1000 parameter draws | no observation noise',fontsize=15)
    for ext in ('png','pdf'):
        fig.savefig(OUT/('uncertainty_components_2d_expanded.'+ext),dpi=200)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,6),constrained_layout=True)
    panel(fig,ax,epi,'Epistemic variance (mean + basis)')
    fig.savefig(OUT/'epistemic_variance_expanded.png',dpi=200)
    plt.close(fig)
    np.savez_compressed(OUT/'expanded_results.npz',X1=X1,X2=X2,fraction=fraction,**fields)
    summary={'range_theta':[-8,8],'range_p':[-20,20],'grid_shape':[241,241],'n_samples':1000,'seed':444,'ranges':{k:[float(v.min()),float(v.max())] for k,v in fields.items()}}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    run()

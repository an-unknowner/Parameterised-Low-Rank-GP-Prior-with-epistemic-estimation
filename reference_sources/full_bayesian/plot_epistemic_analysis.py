"""Plot the revised uncertainty decomposition directly from predict_gmm."""
from pathlib import Path
from types import SimpleNamespace
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from learner import Predict
import utils
import res

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'res'/'epistemic_analysis'

@torch.no_grad()
def run(n_samples=1000,n_grid=121):
    OUT.mkdir(parents=True,exist_ok=True)
    cfg=SimpleNamespace(log_path=str(ROOT/'data/log.pkl'),dataset_path=str(ROOT/'data/dataset.pkl'),device='cuda' if torch.cuda.is_available() else 'cpu',std_a=.5)
    predictor=Predict(cfg)
    model=predictor.model
    dtype=next(model.parameters()).dtype
    trajectory=np.asarray(predictor.dataset['test']['x'][4])
    # Test both noise settings, batching, matrix diagonals, and original GMM moments.
    probe=torch.as_tensor(np.stack([trajectory[:9],trajectory[9:18]]),device=cfg.device,dtype=dtype)
    errors={}
    for noise in (False,True):
        utils.set_seed(117)
        full=model.predict_gmm(probe,n_samples=32,include_noise=noise,return_full_cov=True)
        utils.set_seed(117)
        diag=model.predict_gmm(probe,n_samples=32,include_noise=noise,return_full_cov=False)
        for key in ('var_total','var_epi','var_alea','var_epi_mean','var_epi_phi'):
            torch.testing.assert_close(full[key],diag[key],rtol=2e-5,atol=2e-6)
        original_total=full['component_var'].mean(0)+full['component_mean'].var(0,correction=0)
        torch.testing.assert_close(full['var_total'],original_total,rtol=2e-5,atol=2e-6)
        centered=full['component_mean'].flatten(-2)-full['mean'].flatten(-2)
        phis=full['component_phi']
        original_cov=(phis@model.ker.P0@phis.transpose(-1,-2)).mean(0)+(centered.unsqueeze(-1)@centered.unsqueeze(-2)).mean(0)
        if noise:
            original_cov+=model.stdM_physical.square().reshape(-1)[0]*torch.eye(9,device=cfg.device)
        torch.testing.assert_close(full['cov_total'],original_cov,rtol=2e-5,atol=2e-6)
        torch.testing.assert_close(full['var_epi'],full['var_epi_mean']+full['var_epi_phi'])
        errors[str(noise)]=float((full['var_total']-original_total).abs().max())
    one=model.predict_gmm(probe,n_samples=1,include_noise=False,return_full_cov=False)
    assert torch.count_nonzero(one['var_epi'])==0
    print('Decomposition checks passed: '+str(errors),flush=True)
    utils.set_seed(444)
    grid=predictor.grid_epistemic_gmm(n1=n_grid,n2=n_grid,n_samples=n_samples,include_noise=False)
    X1,X2=grid['X1'],grid['X2']
    epi,alea,total=grid['VAR_epi'],grid['VAR_alea'],grid['VAR_total']
    epi_mean,epi_phi=grid['VAR_mean_output'],grid['VAR_basis_output']
    for name, fig in res.plot_grid_epistemic_gmm(grid).items():
        fig.savefig(OUT/('grid_'+name+'.png'),dpi=180,bbox_inches='tight')
        fig.savefig(ROOT/'res/stage2'/(name+'.png'),dpi=180,bbox_inches='tight')
        plt.close(fig)
    print('Grid figures refreshed',flush=True)
    utils.set_seed(444)
    traj=predictor.traj_epistemic_gmm(4,data='test',n_samples=n_samples,include_noise=False)
    figures=res.plot_traj_epistemic_gmm(traj,include_2d=True)
    for name,fig in figures.items():
        fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight')
        fig.savefig(ROOT/'res/stage2'/(name+'.png'),dpi=180,bbox_inches='tight')
        plt.close(fig)
    train=np.asarray(predictor.dataset['train']['x']).reshape(-1,2)
    points=train[::max(1,len(train)//5000)]
    plt.rcParams.update({'font.size':11})
    def panel(fig,ax,values,title,label='Variance'):
        im=ax.pcolormesh(X1,X2,values,shading='auto',cmap='viridis',rasterized=True)
        ax.scatter(points[:,0],points[:,1],s=1,c='white',alpha=.12,rasterized=True)
        ax.plot(trajectory[:,0],trajectory[:,1],color='#ff735a',lw=1.2,label='Test trajectory 4')
        ax.set(xlabel=r'Roll angle $\theta$ (deg)',ylabel=r'Roll rate $p$ (deg/s)',title=title,xlim=(-4,4),ylim=(-10,10))
        fig.colorbar(im,ax=ax,label=label,shrink=.84)
    fig,axs=plt.subplots(1,2,figsize=(12.8,5),constrained_layout=True)
    panel(fig,axs[0],epi,'Epistemic variance: mean + basis networks',r'Variance $(\mathrm{deg}/\mathrm{s}^2)^2$')
    panel(fig,axs[1],np.sqrt(epi),'Epistemic standard deviation',r'Standard deviation (deg/s$^2$)')
    axs[0].legend(loc='upper right',fontsize=9)
    fig.suptitle(f'Saved BNN model | {n_samples} parameter draws | white points: training states',fontsize=13)
    for ext in ('png','pdf'):
        fig.savefig(OUT/('epistemic_2d.'+ext),dpi=200)
    plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(12,9),constrained_layout=True)
    panels=[(epi,'Epistemic variance (mean + basis)'),(alea,'Aleatoric variance'),(total,'Total predictive variance'),(epi/np.maximum(total,1e-12),'Epistemic / total variance')]
    for i,(ax,(values,title)) in enumerate(zip(axs.flat,panels)):
        panel(fig,ax,values,title,'Fraction' if i==3 else 'Variance')
    fig.suptitle('Revised decomposition | total = epistemic (mean + basis) + aleatoric | no observation noise',fontsize=14)
    for ext in ('png','pdf'):
        fig.savefig(OUT/('uncertainty_components_2d.'+ext),dpi=180)
    plt.close(fig)
    # Keep the original covariance filename current as well.
    from shutil import copyfile
    copyfile(OUT/'cov_epi_heatmap.png',OUT/'epistemic_trajectory_covariance.png')
    np.savez_compressed(OUT/'epistemic_results.npz',X1=X1,X2=X2,var_epi=epi,var_epi_mean=epi_mean,var_epi_phi=epi_phi,var_alea=alea,var_total=total,basis_spread=epi_phi,basis_center=alea,t=traj['t'],cov_epi=traj['cov_epi'],trajectory=trajectory)
    summary={'n_samples':n_samples,'grid_shape':list(X1.shape),'seed':444,'trajectory_epistemic_std_range':[float(traj['std_epi'].min()),float(traj['std_epi'].max())],'trajectory_epistemic_fraction_mean':float(np.mean(traj['var_epi']/traj['var_total'])),'trajectory_mean_network_fraction_mean':float(np.mean(traj['var_epi_mean']/traj['var_total'])),'trajectory_basis_network_fraction_mean':float(np.mean(traj['var_epi_phi']/traj['var_total'])),'total_invariance_max_error':errors}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    run()

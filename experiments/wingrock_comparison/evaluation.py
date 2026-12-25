from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import cholesky, solve_triangular
from threadpoolctl import threadpool_limits

threadpool_limits(1)
Q=np.linspace(0,1,20)
OUT=Path(__file__).resolve().parents[2]/"outputs/wingrock_comparison"
def save(fig,name):
 handles=[];labels=[]
 for ax in fig.axes:
  if ax.get_legend() is not None:
   hh,ll=ax.get_legend_handles_labels()
   for h,l in zip(hh,ll):
    if l not in labels:handles.append(h);labels.append(l)
   ax.get_legend().remove()
 if handles:
  wide=fig.get_figwidth()>4;extra=.5 if wide else .75
  fig.set_figheight(fig.get_figheight()+extra)
  fig.legend(handles,labels,loc='lower center',ncol=2 if wide else 1,frameon=False,fontsize=8)
  fig.tight_layout(pad=.7,rect=(0,extra/fig.get_figheight(),1,1))
 else:fig.tight_layout(pad=.7)
 fig.savefig(OUT/(name+'.pdf'));fig.savefig(OUT/(name+'.png'),dpi=600);plt.close(fig)

def rbf(a,b,h):return np.exp(2*h[0]-.5*np.sum((a[:,None]-b[None,:])**2,axis=-1)/np.exp(2*h[1]))

def rbf_online(x, y, hyper, noise):
    # Leading principal blocks are exactly the chronological GP posteriors.
    # Kernel factorization uses inputs only. Label i enters only innovation i.
    L = cholesky(rbf(x,x,hyper)+(noise**2+1e-8)*np.eye(len(x)),lower=True)
    innovations = solve_triangular(L,y,lower=True)
    diagonal = L.diagonal()
    return y-diagonal*innovations, diagonal**2

def lowrank_online(phi, y, mean, covariance, noise):
    coef = np.zeros(phi.shape[1])
    prediction, variance = [], []
    for f,obs,offset in zip(phi,y,mean):
        p = covariance @ f
        v = noise**2 + f @ p
        mu = offset + f @ coef
        prediction.append(mu)
        variance.append(v)
        coef += p*((obs-mu)/v)
        covariance = covariance-np.outer(p,p)/v
        covariance = (covariance+covariance.T)/2
    return np.array(prediction),np.array(variance)
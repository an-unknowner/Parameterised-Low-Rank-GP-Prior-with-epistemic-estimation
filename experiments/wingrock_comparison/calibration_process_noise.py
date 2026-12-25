"""Causal calibration experiment. Resume by cached training/data; no test-based tuning."""
from pathlib import Path
import sys,json,time
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
sys.path.insert(0,str(Path(__file__).parent))
import numpy as np,pandas as pd,torch
from scipy.special import ndtr,ndtri,logsumexp
from types import SimpleNamespace
import prior_pacoh_timing as t
from evaluation import lowrank_online
from methods.full_bayesian.data import Data_Gen_rand
OUT=t.ROOT/'outputs/calibration_process_noise';OUT.mkdir(exist_ok=True)
Q=[0]+[10.**i for i in range(-10,-2)]
C=[1,1.25,1.5,2,4,8,16,32]
PER=[(0,250),(250,750),(750,2000),(2000,4096)]
src=t.ROOT/'outputs/wingrock_comparison/wingrock_500_full'
xc,xs,yc,ys,noise=torch.load(src/'normalization.pt',weights_only=True)
noise=float(noise);scale=float(ys);center=float(yc)
def data(seed):
 p=OUT/f'data_{seed}.npz'
 if not p.exists():
  np.random.seed(seed)
  g=Data_Gen_rand(SimpleNamespace(device='cpu',dt=.02,tau=.3,stdM=torch.tensor([.01])))
  a=g.collect_data(duration=4096.25*.02,amp=3.,std_a=.5,max_step=.1,alpha=.5)
  np.savez_compressed(p,**{k:a[k] for k in ['x','yn','y','a']})
 a=np.load(p)
 x=(torch.tensor(a['x'])-xc)/xs
 y=((torch.tensor(a['yn'])-yc)/ys).numpy().ravel().astype(float)
 return x,y,a['y'].ravel()
def recur(f,m,y,q):
 n,r=f.shape;P=np.eye(r);w=np.zeros(r);mu=np.empty(n);v=np.empty(n);trace=np.empty(n)
 for i in range(n):
  if i:P+=q*np.eye(r)
  a=f[i];p=P@a;v[i]=noise**2+a@p;mu[i]=m[i]+a@w
  K=p/v[i];w+=K*(y[i]-mu[i]);A=np.eye(r)-np.outer(K,a)
  P=A@P@A.T+noise**2*np.outer(K,K);P=(P+P.T)/2
  trace[i]=np.trace(P)
 assert np.isfinite(mu).all() and (v>0).all()
 return mu,v,trace
def metrics(y,truth,mu,v,kind='mix'):
 mean=mu.mean(0);total=v.mean(0)+mu.var(0)
 if kind=='within':mu=mean[None];v=v.mean(0)[None];total=v[0]
 if kind=='moment':mu=mean[None];v=total[None]
 pit=ndtr((y[None]-mu)/np.sqrt(v)).mean(0)
 logp=logsumexp(-.5*(np.log(2*np.pi*v)+(y[None]-mu)**2/v),axis=0)-np.log(len(mu))
 # Exact equal-tail mixture quantiles by vectorized bisection.
 widths=[]
 for alpha in [.5,.9,.95]:
  bounds=[]
  for prob in [(1-alpha)/2,(1+alpha)/2]:
   lo=(mu-12*np.sqrt(v)).min(0);hi=(mu+12*np.sqrt(v)).max(0)
   for _ in range(42):
    mid=(lo+hi)/2;below=ndtr((mid[None]-mu)/np.sqrt(v)).mean(0)<prob
    lo=np.where(below,mid,lo);hi=np.where(below,hi,mid)
   bounds.append((lo+hi)/2)
  widths.append((bounds[1]-bounds[0])*scale)
 z=(y-mean)/np.sqrt(total);r=ndtri(np.clip(pit,1e-12,1-1e-12))
 return dict(pit=pit,nlpd=-logp+np.log(scale),sq=(mean*scale+center-truth)**2,z=z,r=r,
             cov50=(pit>=.25)&(pit<=.75),cov90=(pit>=.05)&(pit<=.95),cov95=(pit>=.025)&(pit<=.975),
             width50=widths[0],width90=widths[1],width95=widths[2],mean=mean*scale+center,
             total_variance=total*scale**2,within_variance=v.mean(0)*scale**2)
def summary(d,a=0,b=4096):
 u=d['pit'][a:b];z=d['z'][a:b];r=d['r'][a:b]
 return dict(CE=np.abs((u[:,None]<=np.linspace(0,1,20)).mean(0)-np.linspace(0,1,20)).mean(),
 CE99=np.abs((u[:,None]<=np.arange(1,100)/100).mean(0)-np.arange(1,100)/100).mean(),
 NLPD=d['nlpd'][a:b].mean(),RMSE=np.sqrt(d['sq'][a:b].mean()),zmean=z.mean(),zstd=z.std(),
 rmean=r.mean(),rstd=r.std(),**{k:d[k][a:b].mean() for k in ['cov50','cov90','cov95','width50','width90','width95']})
def features(model,x):
 with torch.inference_mode():
  if hasattr(model,'outputs'):m,f=model.outputs(x.to(t.device))
  else:
   m,f=model(x.to(t.device));m=m[None];f=f[None]
 return m.cpu().numpy()[...,0],f.cpu().numpy().astype(float)
def train(seed,k):
 path=OUT/f'model_s{seed}_k{k}.pt'
 cfg=t.build_config();cfg.dx,cfg.dy,cfg.dz=2,1,4;cfg.device=t.device;cfg.dropout=0;cfg.flag_normalize=False
 cfg.stdM=torch.tensor([noise]);cfg.task_objective='marginal_likelihood';cfg.n_particles=k
 torch.manual_seed(seed)
 model=t.PACOH(cfg) if k else t.LowRankPrior(cfg).to(t.device)
 if path.exists():model.load_state_dict(torch.load(path,map_location=t.device,weights_only=True));return model.eval()
 xx=torch.tensor(t.data['x'][t.indices[:500]],device=t.device);yy=torch.tensor(t.data['yn'][t.indices[:500]],device=t.device)
 xx=(xx-xc.to(t.device))/xs.to(t.device);yy=(yy-yc.to(t.device))/ys.to(t.device)
 opt=torch.optim.Adam([model.particles] if k else model.parameters(),lr=.002)
 start=time.time()
 for step in range(3000):
  opt.zero_grad()
  if k:
   objective,_=model.log_target(xx,yy,500)
   score=torch.autograd.grad(objective.sum(),model.particles)[0]
   model.particles.grad=-t.svgd_direction(model.particles,score)[0].detach()
  else:
   m,f=model(xx);loss=-t.low_rank_log_prob(yy,m,f,torch.tensor(noise,device=t.device)).mean()
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10)
  opt.step()
  if (step+1)%250==0:print('TRAIN',seed,k,step+1,time.time()-start,flush=True)
 torch.save(model.state_dict(),path)
 (OUT/f'train_s{seed}_k{k}.json').write_text(json.dumps(dict(seed=seed,particles=k,seconds=time.time()-start,steps=3000)))
 return model.eval()
def run_model(model,label):
 cache={}
 for seed in list(range(12000,12020))+list(range(22000,22030))+[9101,9202,9303]:
  x,y,truth=data(seed);m,f=features(model,x);cache[seed]=(y,truth,m,f)
 def pred(seed,q,mode='dynamic',c=1):
  y,truth,m,f=cache[seed];rs=[recur(a,b,y,q if mode=='dynamic' else 0) for a,b in zip(f,m)]
  mu=np.stack([r[0] for r in rs]);v=np.stack([r[1] for r in rs])
  if mode=='instant':v+=q*np.sum(f*f,axis=-1)
  return y,truth,mu,v*c
 search=[]
 for mode,grid in [('dynamic',Q),('instant',Q),('scale',C)]:
  for value in grid:
   vals=[]
   for seed in range(12000,12020):
    y,tr,mu,v=pred(seed,value if mode!='scale' else 0,mode,value if mode=='scale' else 1)
    # selection uses NLPD and RMSE only; no expensive quantiles
    lp=logsumexp(-.5*(np.log(2*np.pi*v)+(y[None]-mu)**2/v),axis=0)-np.log(len(mu))
    e=(mu.mean(0)*scale+center-tr)**2
    vals.append((np.mean([(-lp[a:b]).mean() for a,b in PER])+np.log(scale),e.mean()))
   search.append(dict(model=label,mode=mode,value=value,NLPD=np.mean([x[0] for x in vals]),RMSE=np.sqrt(np.mean([x[1] for x in vals]))))
 s=pd.DataFrame(search);s.to_csv(OUT/f'validation_{label}.csv',index=False)
 baseline=s[(s['mode']=='dynamic')&(s.value==0)].iloc[0].RMSE
 chosen={}
 for mode in ['dynamic','instant','scale']:
  eligible=s[(s['mode']==mode)&(s.RMSE<=1.05*baseline)]
  chosen[mode]=float(eligible.sort_values('NLPD').iloc[0].value)
 (OUT/f'selection_{label}.json').write_text(json.dumps(chosen))
 print('SELECT',label,chosen,flush=True)
 rows=[]
 for mode,value in [('baseline',0),*chosen.items()]:
  for seed in list(range(22000,22030))+[9101,9202,9303]:
   y,tr,mu,v=pred(seed,value if mode!='scale' else 0,mode,value if mode=='scale' else 1)
   for kind in (['mix','within','moment'] if len(mu)>1 else ['mix']):
    d=metrics(y,tr,mu,v,kind)
    for a,b in [(0,4096),*PER]:rows.append(dict(model=label,mode=mode,kind=kind,seed=seed,start=a,end=b,**summary(d,a,b)))
    np.savez_compressed(OUT/f'point_{label}_{mode}_{kind}_{seed}.npz',**d)
 pd.DataFrame(rows).to_csv(OUT/f'metrics_{label}.csv',index=False)
 return chosen
def main():
 protocol=dict(date='2026-12-04',dt=.02,points=4096,validation=list(range(12000,12020)),test=list(range(22000,22030)),
 diagnostic=[9101,9202,9303],q_grid=Q,c_grid=C,seeds=[101,102,103,104,105],particles=[0,5],
 training_tasks=500,points_per_training_task=750,steps=3000,lr=.002,objective='marginal_likelihood',
 selection='equal task-period NLPD, RMSE <= 1.05 baseline',weighting='fixed equal particles')
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
 cfg=t.build_config();cfg.dx,cfg.dy,cfg.dz=2,1,4
 model=t.LowRankPrior(cfg).to(t.device);model.load_state_dict(torch.load(src/'prior_3000.pt',weights_only=True,map_location=t.device))
 # Direct numerical verification of Joseph recursion against old static update.
 x,y,tr=data(9101);m,f=features(model,x);a,b,_=recur(f[0],m[0],y,0);aa,bb=lowrank_online(f[0],y,m[0],np.eye(4),noise)
 assert np.allclose(a,aa,atol=1e-7) and np.allclose(b,bb,atol=1e-7)
 print('BASELINE_RECURSION_PASS',flush=True)
 run_model(model.eval(),'original')
 for seed in protocol['seeds']:
  for k in protocol['particles']:run_model(train(seed,k),f's{seed}_k{k}')
 print('COMPLETE',flush=True)
if __name__=='__main__':main()

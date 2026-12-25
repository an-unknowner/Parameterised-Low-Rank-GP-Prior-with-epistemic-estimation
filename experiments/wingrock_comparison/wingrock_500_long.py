from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
"""Compare longer Wingrock Prior GP training with the same fitted RBF GP."""
import json
import pickle
import time
import sys
import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr

import prior_pacoh_timing as t
import evaluation as b
from evaluation import lowrank_online, rbf_online

alternate='--alternate' in sys.argv
full=True
out=t.OUT.parent/('wingrock_500_alternate' if alternate else ('wingrock_500_full' if full else 'wingrock_500_long'))
out.mkdir(exist_ok=True)
checkpoints={}
def save(step,model,elapsed,stats):
    if step in (200,1000,2000,3000):
        checkpoints[step]=elapsed
        torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},out/f'prior_{step}.pt')

sample_ids=np.arange(t.data['x'].shape[1]) if full else t.ids
if full:
    assert len(sample_ids)==750
model,stats,x,y=t.trial(500,0,1,steps=3000,checkpoint=save,sample_ids=sample_ids,alternate=alternate)
xc,xs,yc,ys,sd=[v.detach().cpu() for v in stats]
torch.save((xc,xs,yc,ys,sd),out/'normalization.pt')
noise=float(sd)
b.NOISE=noise
start=time.perf_counter()
if full:
    from scipy.optimize import minimize
    xd,yd=x.double(),y.double()
    eye=torch.eye(len(sample_ids),device=x.device,dtype=torch.float64)
    # Exact per-task likelihood, processed in batches to bound memory.
    def objective(h):
        amplitude,length=np.exp(2*np.asarray(h))
        value=torch.zeros((),device=x.device,dtype=torch.float64)
        for xb,yb in zip(xd.split(16),yd.split(16)):
            dist=torch.cdist(xb,xb).square()
            kernel=amplitude*torch.exp(-dist/(2*length))
            L=torch.linalg.cholesky(kernel+(noise**2+1e-8)*eye)
            u=torch.linalg.solve_triangular(L,yb,upper=False)
            value+=.5*u.square().sum()+L.diagonal(dim1=-2,dim2=-1).log().sum()
        return float(value)
    opt=minimize(objective,[0.,0.],method='L-BFGS-B',bounds=[(-3,3)]*2,options={'maxiter':40})
    hyper=opt.x
    print('RBF optimizer',opt.success,opt.message,opt.nit,opt.nfev,hyper,flush=True)
else:
    hyper=b.fit_gp(x.cpu().numpy().astype(float),y.cpu().numpy()[...,0].astype(float))
rbf_fit=time.perf_counter()-start
with t.DATASET.open('rb') as stream:
    test=t.load_legacy(stream,'full_bayesian')['test']
tasks=[]
for xx,yy,truth in zip(test['x'],test['yn'],test['y']):
    z=(torch.as_tensor(xx,dtype=torch.float32)-xc)/xs
    obs=((torch.as_tensor(yy,dtype=torch.float32)-yc)/ys).numpy().ravel().astype(float)
    tasks.append((z,obs,truth.ravel()))

def evaluate(method,step,train_seconds):
    predictions=[]
    t.sync()
    start=time.perf_counter()
    for z,obs,truth in tasks:
        if method=='RBF GP':
            result=rbf_online(z.numpy().astype(float),obs,hyper,noise)
        else:
            with torch.no_grad():
                m,f=model(z.to(t.device))
            f=f.cpu().numpy().astype(float)
            result=lowrank_online(f,obs,m.cpu().numpy().ravel(),np.eye(f.shape[1]),noise)
        predictions.append(result)
    t.sync()
    elapsed=time.perf_counter()-start
    sse,points=0.,0
    counts=np.zeros(len(b.Q))
    for (z,obs,truth),(mu,var) in zip(tasks,predictions):
        assert np.isfinite(mu).all() and np.all(var>0)
        sse += np.sum((mu*float(ys)+float(yc)-truth)**2)
        pit=np.clip(ndtr((obs-mu)/np.sqrt(var)),np.nextafter(0.,1.),np.nextafter(1.,0.))
        counts+=(pit[:,None]<=b.Q).sum(0)
        points+=len(obs)
    assert points==12500
    return dict(method=method,steps=step,training_seconds=train_seconds,evaluation_seconds=elapsed,
                points=points,RMSE=np.sqrt(sse/points),CE=np.abs(counts/points-b.Q).mean())

rows=[]
example={}
baseline=evaluate('RBF GP',None,rbf_fit)
example['RBF GP']=rbf_online(tasks[0][0].numpy().astype(float),tasks[0][1],hyper,noise)
for step,seconds in checkpoints.items():
    model.load_state_dict(torch.load(out/f'prior_{step}.pt',map_location=t.device,weights_only=True))
    model.eval()
    rows.append(evaluate('Prior GP',step,seconds))
    if step==1000:
        z,obs,_=tasks[0]
        with torch.no_grad():
            m,f=model(z.to(t.device))
        f=f.cpu().numpy().astype(float)
        example['Prior GP']=lowrank_online(f,obs,m.cpu().numpy().ravel(),np.eye(f.shape[1]),noise)
    print(pd.DataFrame([rows[-1],baseline]).to_string(index=False),flush=True)
df=pd.DataFrame([*rows,baseline])
df.to_csv(out/'summary.csv',index=False)
if alternate:
    joint=pd.read_csv(t.OUT.parent/'wingrock_500_full'/'summary.csv')
    joint=joint[joint.method=='Prior GP'].copy()
    joint['method']='Prior GP joint'
    compared=df.copy()
    compared.loc[compared.method=='Prior GP','method']='Prior GP alternating'
    comparison=pd.concat([compared,joint],ignore_index=True).sort_values(['steps','method'])
    comparison.to_csv(out/'comparison.csv',index=False)
    print(comparison.to_string(index=False),flush=True)
(out/'protocol.json').write_text(json.dumps(dict(training=t.rows[-1],rbf_log_hyperparameters=hyper.tolist(),
  train_task_order=t.indices[:500].tolist(),sample_indices=sample_ids.tolist(),
  rbf_optimizer=(dict(success=bool(opt.success),iterations=int(opt.nit),evaluations=int(opt.nfev),message=str(opt.message)) if full else None),
  evaluation='50 original trajectories, causal prediction then update'),indent=2))
import matplotlib.pyplot as plt
b.OUT=out
figures=''
timestamp=np.asarray(test['t'][0]).ravel() if 't' in test else (np.arange(len(tasks[0][2]))+1)*.02
for name,(mu,var) in example.items():
    mean=mu*float(ys)+float(yc)
    physical_variance=var*float(ys)**2
    sd=np.sqrt(physical_variance)
    fig,ax=plt.subplots(figsize=(7,2.8))
    ax.plot(timestamp,tasks[0][2],'k-',label='Noise-free truth')
    ax.plot(timestamp,mean,'--',label='Predictive mean')
    ax.fill_between(timestamp,mean-1.96*sd,mean+1.96*sd,alpha=.25,label='95% predictive interval')
    ax.set(xlabel='Time (s)',ylabel='Roll acceleration term (deg/s²)')
    ax.legend()
    stem=name.lower().replace(' ','_')+'_trajectory'
    b.save(fig,stem)
    pd.DataFrame(dict(time=timestamp,truth=tasks[0][2],mean=mean,variance=physical_variance)).to_csv(out/f'{stem}.csv',index=False)
    label='Prior GP (1,000 steps)' if name=='Prior GP' else name
    figures+=f'<h2>{label}</h2><img src="{stem}.png" width="750"><p><a href="{stem}.pdf">PDF</a> · <a href="{stem}.csv">逐点均值与方差</a></p>'
schedule='均值组与 φ+P 组按 1∶1 轮流更新。每一步只更新一组。' if alternate else '均值、基函数和协方差参数联合更新。'
(out/'report.html').write_text(f'<meta charset="utf-8"><h1>Wingrock 500 轨迹训练步数对照</h1><p>秩 4，500 条训练轨迹各用 {len(sample_ids)} 点。{schedule} RBF GP 共享一个幅值和长度尺度，各轨迹边际似然求和。计时覆盖优化和整测试集条件预测，分别记录。</p>'+(comparison if alternate else df).round(6).to_html(index=False)+figures+'<p><a href="protocol.json">实验设置</a> · <a href="summary.csv">计时与指标</a></p>',encoding='utf-8')


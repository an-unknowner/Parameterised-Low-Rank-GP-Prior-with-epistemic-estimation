from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
"""Time causal streaming on independent long Wingrock simulations."""
import json
import time
import sys
from types import SimpleNamespace

import prior_pacoh_timing as t
import evaluation as b
from methods.full_bayesian.data import Data_Gen_rand
from scipy.linalg import solve_triangular
from evaluation import rbf_online, lowrank_online
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

source = t.OUT.parent/'wingrock_500_full'
process_noise = globals().get("process_noise", 0.0)
out = t.OUT.parent / globals().get("output_name", "wingrock_streaming")
out.mkdir(exist_ok=True)
model = t.LowRankPrior(t.build_config()).cpu().eval()
model.load_state_dict(torch.load(source/'prior_3000.pt',map_location='cpu',weights_only=True))
xc,xs,yc,ys,noise = torch.load(source/'normalization.pt',map_location='cpu',weights_only=True)
noise = float(noise)
hyper = json.loads((source/'protocol.json').read_text())['rbf_log_hyperparameters']
kernel_var, length_sq = np.exp(2*np.asarray(hyper))
npoints = 4096
rows = []
paths = []
for seed in [9101,9202,9303]:
    np.random.seed(seed)
    gen = Data_Gen_rand(SimpleNamespace(device='cpu',dt=.02,tau=.3,stdM=torch.tensor([.01])))
    path = gen.collect_data(duration=(npoints+.25)*.02,amp=3.,std_a=.5,max_step=.1,alpha=.5)
    xx = (torch.tensor(path['x'],dtype=torch.float32)-xc)/xs
    yy = ((torch.tensor(path['yn'],dtype=torch.float32)-yc)/ys).numpy().ravel().astype(float)
    paths.append((xx,yy,np.asarray(path['y']).ravel()))
if '--score' in sys.argv:
    from scipy.special import ndtr
    rows=[]
    diagnostics=[]
    for seed,(xx,yy,truth) in zip([9101,9202,9303],paths):
        with torch.inference_mode():
            m,f=model(xx)
        results={
            'Prior GP':lowrank_online(f.numpy().astype(float),yy,m.numpy().ravel(),np.eye(4),noise),
            'RBF GP':rbf_online(xx.numpy().astype(float),yy,hyper,noise),
        }
        for name,(mu,var) in results.items():
            assert np.isfinite(mu).all() and np.all(var>0)
            residual=mu*float(ys)+float(yc)-truth
            std=np.sqrt(var)*float(ys)
            z=(yy-mu)/np.sqrt(var)
            diagnostics.append(pd.DataFrame(dict(seed=seed,method=name,index=np.arange(len(yy)),
                time_s=(np.arange(len(yy))+1)*.02,truth=truth,mean=mu*float(ys)+float(yc),
                error=residual,std=std,pit=ndtr(z),z=z)))
            if name=='RBF GP':
                from scipy.linalg import cho_factor,cho_solve
                i=int(np.argmax(abs(residual)))
                x=xx.numpy().astype(float)
                k=b.rbf(x[i:i+1],x[:i],hyper).ravel()
                direct_mean=0.
                direct_var=kernel_var+noise**2+1e-8
                if i:
                    K=b.rbf(x[:i],x[:i],hyper)
                    K.flat[::i+1]+=noise**2+1e-8
                    factor=cho_factor(K,lower=True)
                    direct_mean=k@cho_solve(factor,yy[:i])
                    direct_var-=k@cho_solve(factor,k)
                assert np.allclose([mu[i],var[i]],[direct_mean,direct_var],atol=1e-8)
                if i:
                    reference=(t.data['x'].reshape(-1,2)-xc.numpy())/xs.numpy()
                    print(seed,'peak input',x[i]*xs.numpy()+xc.numpy(),
                          'training range',t.data['x'].min((0,1)),t.data['x'].max((0,1)),
                          'nearest standardized distance training/history',
                          np.linalg.norm(reference-x[i],axis=1).min(),
                          np.linalg.norm(x[:i]-x[i],axis=1).min(),
                          'RBF length scale',np.sqrt(length_sq),flush=True)
            for start,end in [(0,len(yy)),(0,250),(250,750),(750,2000),(2000,len(yy))]:
                pit=np.clip(ndtr((yy[start:end]-mu[start:end])/np.sqrt(var[start:end])),
                            np.nextafter(0.,1.),np.nextafter(1.,0.))
                count=(pit[:,None]<=b.Q).sum(0)
                error=mu[start:end]*float(ys)+float(yc)-truth[start:end]
                rows.append(dict(seed=seed,method=name,start=start,end=end,points=len(error),
                                 sse=np.sum(error**2),**{f'q{i}':v for i,v in enumerate(count)}))
    raw=pd.DataFrame(rows)
    raw.to_csv(out/'accuracy_by_trajectory.csv',index=False)
    a=raw.groupby(['start','end','method']).sum(numeric_only=True)
    a['RMSE']=np.sqrt(a.sse/a.points)
    a['CE']=np.abs(a[[f'q{i}' for i in range(len(b.Q))]].div(a.points,axis=0).to_numpy()-b.Q).mean(1)
    summary=a[['points','RMSE','CE']]
    summary.to_csv(out/'accuracy.csv')
    detail=pd.concat(diagnostics,ignore_index=True)
    detail.to_csv(out/'accuracy_pointwise.csv',index=False)
    for seed,g in detail[detail.method=='RBF GP'].groupby('seed'):
        top=g.loc[g.error.abs().idxmax()]
        largest=(g.error**2).nlargest(20)
        print(seed, 'RMSE',np.sqrt(np.mean(g.error**2)),'top20 SSE share',largest.sum()/np.sum(g.error**2),
              'max point',top.to_dict(),'std median',g['std'].median(),flush=True)
    print(summary.to_string())
    sys.exit(0)
for _ in range(30):
    with torch.inference_mode():
        model(paths[0][0][0])
for seed,(xx,yy,_) in zip([9101,9202,9303],paths):
    x = xx.numpy().astype(float)
    factor = np.empty((npoints,npoints))
    innovation = np.empty(npoints)
    rbf_predictions = np.empty((npoints,2))
    prior_predictions = np.empty((npoints,2))
    covariance = np.eye(4)
    coefficients = np.zeros(4)
    with torch.inference_mode():
        for i,(xt,obs) in enumerate(zip(xx,yy)):
            start=time.perf_counter_ns()
            m,f=model(xt)
            phi=f.numpy().astype(float).ravel()
            if i and process_noise:
                covariance.flat[::5] += process_noise
            direction=covariance@phi
            vp=noise**2+phi@direction
            mp=m.item()+phi@coefficients
            mid=time.perf_counter_ns()
            coefficients+=direction*((obs-mp)/vp)
            covariance-=np.outer(direction,direction)/vp
            end=time.perf_counter_ns()
            rows.append((seed,i,'Prior GP',mid-start,end-mid))
            prior_predictions[i]=mp,vp
            start=time.perf_counter_ns()
            if i:
                delta=x[:i]-x[i]
                cross=kernel_var*np.exp(-np.einsum('ij,ij->i',delta,delta)/(2*length_sq))
                solved=solve_triangular(factor[:i,:i],cross,lower=True,check_finite=False)
                mr=solved@innovation[:i]
                vr=kernel_var+noise**2+1e-8-solved@solved
            else:
                solved=np.empty(0)
                mr,vr=0.,kernel_var+noise**2+1e-8
            mid=time.perf_counter_ns()
            root=np.sqrt(vr)
            factor[i,:i]=solved
            factor[i,i]=root
            innovation[i]=(obs-mr)/root
            end=time.perf_counter_ns()
            rows.append((seed,i,'RBF GP',mid-start,end-mid))
            rbf_predictions[i]=mr,vr
    q=250
    expected=np.column_stack(rbf_online(x[:q],yy[:q],hyper,noise))
    assert np.allclose(expected,rbf_predictions[:q],atol=1e-8)
    with torch.no_grad():
        m,f=model(xx[:q])
    if process_noise:
        from calibration_process_noise import recur
        expected = np.column_stack(recur(f.numpy().astype(float), m.numpy().ravel(), yy[:q], process_noise)[:2])
    else:
        expected=np.column_stack(lowrank_online(f.numpy().astype(float),yy[:q],m.numpy().ravel(),np.eye(4),noise))
    assert np.allclose(expected,prior_predictions[:q],atol=2e-5)
    print(seed,'stream complete; verified first 250 points',flush=True)

raw=pd.DataFrame(rows,columns=['seed','history','method','predict_ns','update_ns'])
raw['total_ms']=(raw.predict_ns+raw.update_ns)/1e6
raw.to_csv(out/'per_step.csv',index=False)
ranges=[(25,75),(225,275),(700,800),(1450,1550),(1950,2050),(2950,3050),(3950,4050)]
summary=[]
for lo,hi in ranges:
    for name,g in raw[raw.history.between(lo,hi-1)].groupby('method'):
        summary.append(dict(history=(lo+hi)//2,method=name,median_ms=g.total_ms.median(),
                            p95_ms=g.total_ms.quantile(.95),updates=len(g)))
s=pd.DataFrame(summary)
s.to_csv(out/'summary.csv',index=False)
b.OUT=out
fig,ax=plt.subplots(figsize=(7,2.8))
for (name,g),style in zip(s.groupby('method'),['-o','--s']):
    ax.semilogy(g.history * .02,g.median_ms,style,label=name)
ax.set(xlabel='Elapsed trajectory time (s)',ylabel='Median online step time (ms)')
if process_noise:
    ax.set_title(f'Prior GP process noise q={process_noise:g} | Single CPU thread')
    ax.axhline(20, linestyle=':', color='gray', label='20 ms sampling interval')
ax.legend()
b.save(fig,'streaming_latency')
(out/'report.html').write_text('<meta charset="utf-8"><h1>Wingrock 在线递推耗时</h1><p>沿用联合更新秩4、3000步的Prior GP和同训练数据拟合的RBF GP。3条新仿真轨迹各4096点（81.92 s），CPU单线程。Prior GP 白化系数过程噪声 q='+str(process_noise)+'。预测包含均值与含噪边际方差，随后读入当步标签更新。RBF增量维护Cholesky因子，Prior GP包含单点神经网络特征提取。</p><img width="750" src="streaming_latency.png">'+s.round(5).to_html(index=False)+'<p><a href="per_step.csv">逐点用时</a> · <a href="streaming_latency.pdf">矢量图</a></p>',encoding='utf-8')
print(s.to_string(index=False),flush=True)



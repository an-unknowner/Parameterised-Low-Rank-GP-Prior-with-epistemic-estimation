from six_base import *
from evaluation import Q,rbf,solve_triangular
from scipy.special import ndtr
from threadpoolctl import threadpool_limits
threadpool_limits(1)
data=np.load(ROOT/'test.npz')
names=['Prior GP','PACOH-GP','RBF GP','NF']
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--rank',type=int,default=4,choices=[4,6,8,12])
rank=parser.parse_args().rank
base=ROOT
if rank!=4:
    ROOT=base/f'rank{rank}'
    names=names[:2]
rows=[]; paths=[]; steps=[]; norms=[]
def ce(p):
    return abs((p[...,None]<=Q).mean(-2)-Q).mean(-1)
def pit(y,m,v):
    return ndtr((y-m)/np.sqrt(v)).mean(0).clip(1e-300,np.nextafter(1.,0.))
def posterior(z,y,h,F,b,sd):
    if F is None:
        K=rbf(z[:300],z,h)
        diag=np.full(600,np.exp(2*h[0]))
        jitter=1e-8
    else:
        K=F[:300]@F.T
        diag=(F[300:]**2).sum(1)
        jitter=0
    L=np.linalg.cholesky(K[:,:300]+(sd**2+jitter)*np.eye(300))
    solve=lambda v:solve_triangular(L,v,lower=True)
    u=solve(y-b[:300])
    A=solve(K[:,300:])
    return (y-L.diagonal()*u,L.diagonal()**2-sd**2-jitter,
            b[300:]+np.cumsum(A*u[:,None],0),diag-np.cumsum(A*A,0))
@torch.no_grad()
def evaluate(n,name,j):
    z=np.vstack([data['x'][j],data['grid'][j]])
    obs=data['yn'][j]
    h=None
    if name in names[:2]:
        k=10 if name==names[1] else 0
        model,stats=get_model(ROOT/'checkpoints'/f'n{n}_k{k}.pt',k)
        xc,xs,yc,ys,sd=[v.numpy() for v in stats]
        if j==0:
            pos=0
            for key,p in (model.template if k else model).named_parameters():
                if p.ndim==2 and key.endswith('.weight'):
                    w=model.particles[:,pos:pos+p.numel()].reshape(k,*p.shape) if k else p[None]
                    limit=4 if key.startswith('mean.') else 2
                    value=float(torch.linalg.matrix_norm(w.double(),ord=2).max())
                    assert value<=limit+1e-5
                    norms.append((n,name,key,value,limit))
                pos+=p.numel()
        inp=torch.tensor((z-xc)/xs,dtype=torch.float32)[None]
        out=model.outputs(inp) if k else [v[None] for v in model(inp)]
        b,F=[v[:,0].double().numpy() for v in out]
        assert F.shape[-1]==rank
        b=b[...,0]
    else:
        saved=torch.load(ROOT/f'base{n}.pt',weights_only=True)
        xc,xs,yc,ys,sd=saved['stats']
        z=(z-xc)/xs
        b=np.zeros((1,len(z)))
        if name=='NF':
            model=nf.Features(2).double().eval()
            model.load_state_dict(saved['state'])
            F=model(torch.tensor(z,dtype=torch.double)).numpy()[None]*sd*1000
        else:
            F=[None];h=np.array(saved['h'])
    yc,ys,sd=[float(np.asarray(t).item()) for t in (yc,ys,sd)]
    m,v,g,w=map(np.stack,zip(*(posterior(z,(obs-yc)/ys,h,f,o,sd) for f,o in zip(F,b))))
    assert min(v.min(),w.min())>0
    m,g=m*ys+yc,g*ys+yc
    v,w=v*ys**2,w*ys**2
    y=data['y'][j];truth=data['truth'][j]
    p=pit(y,m,v)
    err=(m.mean(0)-y)**2
    rm=np.sqrt(((g.mean(0)-truth)**2).mean(1))
    cal=ce(pit(truth,g,w))
    for t in range(300):
        paths.append((n,name,REGIONS[j],t+1,y[t],m[:,t].mean(),np.sqrt(v[:,t].mean()+m[:,t].var()),p[t]))
        steps.append((n,name,REGIONS[j],t+1,rm[t],cal[t]))
    for start in (0,50):
        rows.append((n,name,REGIONS[j],start+1,np.sqrt(err[start:].mean()),ce(p[start:]),rm[start:].mean(),cal[start:].mean()))
keys=['N','method','region']
for n in COUNTS:
    if not (base/f'base{n}.pt').exists() or not (ROOT/'checkpoints'/f'n{n}_k10.pt').exists():break
    for name in names:
        for j in range(2):evaluate(n,name,j)
    print('evaluated',n)
metrics=['Trajectory RMSE','Trajectory CE','Grid RMSE','Grid CE']
df=pd.DataFrame(rows,columns=keys+['start']+metrics)
assert len(df) and np.isfinite(df[metrics]).all().all()
trace=pd.DataFrame(paths,columns=keys+['step','truth','mean','sd','pit'])
for file,frame in [('summary',df),('trajectory',trace),('by_step',pd.DataFrame(steps,columns=keys+['step','RMSE','CE'])),('norms',pd.DataFrame(norms,columns=['N','method','layer','max_norm','limit']))]:
    frame.to_csv(ROOT/(file+'.csv'),index=False)
for start in (1,51):
    fig,axes=plt.subplots(2,4,figsize=(15,7),layout='constrained')
    for j,r in enumerate(REGIONS):
        for ax,metric in zip(axes[j],metrics):
            for name in names:
                s=df.query('region==@r and method==@name and start==@start')
                ax.plot(s.N,s[metric],'o-',label=name)
            ax.set(xscale='log',xticks=COUNTS,xticklabels=COUNTS,title=metric,xlabel='Training trajectories')
            if 'RMSE' in metric:ax.set_yscale('log')
            ax.grid(alpha=.2)
        axes[j,0].set_ylabel(r+'  |  deg/s²')
    fig.suptitle(f'Wingrock   /   steps {start}–300')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=4)
    fig.savefig(ROOT/f'curves{start}.png',dpi=175)
    plt.close(fig)
for n in df.N.unique():
    fig,axes=plt.subplots(4,2,figsize=(13,9),layout='constrained',sharex=True)
    for j,r in enumerate(REGIONS):
        for i,name in enumerate(names):
            s=trace.query('region==@r and method==@name and N==@n')
            ax=axes[i,j]
            ax.plot(s.step,s.truth,color='black',lw=1.4,label='Truth')
            ax.plot(s.step,s['mean'],color=f'C{i}',lw=1,ls='--',label='Prediction')
            ax.set_ylabel(name)
            ax.grid(alpha=.18)
            if not i:ax.set_title(r)
            if i==3:ax.set_xlabel('Online step')
    fig.suptitle(f'Wingrock  /  N = {n}  /  pre-update disturbance prediction (deg/s²)   •   black = truth')
    fig.savefig(ROOT/f'trace{n}.png',dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(4,2,figsize=(13,9),layout='constrained',sharex=True)
    for j,r in enumerate(REGIONS):
        for i,name in enumerate(names):
            s=trace.query('region==@r and method==@name and N==@n and step>=51')
            ax=axes[i,j]
            ax.axhline(0,color='#405060',lw=.7)
            ax.fill_between(s.step.to_numpy(),-2*s.sd.to_numpy(),2*s.sd.to_numpy(),color=f'C{i}',alpha=.18)
            ax.plot(s.step,s['mean']-s.truth,color=f'C{i}',lw=1)
            ax.set_ylabel(name)
            ax.grid(alpha=.18)
            if not i:ax.set_title(r)
            if i==3:ax.set_xlabel('Online step')
    fig.suptitle(f'N = {n}   /   Prediction minus truth (deg/s²)   /   shading: ±2 predictive SD   /   individual scales')
    fig.savefig(ROOT/f'errors{n}.png',dpi=160)
    plt.close(fig)

print(df.tail(8).round(5).to_string(index=False))


"""Run from repository root with python -m experiments.cubic_online."""
from pathlib import Path
from types import SimpleNamespace
import torch as t
from torch import nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from methods.pacoh_svgd.model import PACOH, svgd_direction
from methods.neural_fly.model import Features

out = Path("outputs/cubic_online")
out.mkdir(exist_ok=True, parents=True)
t.set_num_threads(1)
t.set_default_dtype(t.float64)
noise = .1
Q = 1e-6
FORGETTING = .99
grid = t.linspace(-2.,2.,201)[None,:,None]
levels = t.arange(1,20)/20
z = 2**.5*t.erfinv(levels)
rows, curves = [], {}

def data(n, radius):
    abc = t.tensor([1.,-.5,.5]) + .6*t.randn(n,1,3)
    x = radius*(2*t.rand(n,32,1)-1)
    def f(u):
        a,b,c = abc.split(1,-1)
        return ((a*u+b)*u+c)*u
    return abc,x,f(x)+noise*t.randn_like(x),f(grid)

def prior(k,sn):
    t.manual_seed(seed)
    cfg = SimpleNamespace(dx=1,dy=1,dz=4,jitter=1e-6,dropout=0.,device='cpu',
        prior_mlp_width=[24,32,24],prior_std_rho=-1.5,n_particles=k,
        stdM=noise,spectral=sn,spectral_limit=2.)
    model = PACOH(cfg)
    opt = model.make_optimizer(.004)
    for _ in range(600):
        opt.zero_grad()
        target,_ = model.log_target(X,Y,len(X))
        score, = t.autograd.grad(target.sum(),model.particles)
        direction = score if k==1 else svgd_direction(model.particles.detach(),score)[0]
        model.particles.grad = -direction
        opt.step()
    @t.no_grad()
    def predict(x,y,q=Q):
        # Identity normalization, white weights z_1 ~ N(0,I).
        cm,F = model.outputs(x)
        gm,H = model.outputs(grid.expand(len(x),-1,-1))
        I = t.eye(F.size(-1))
        P = I
        w = F.new_zeros(*F.shape[:2],F.size(-1),1)
        for i in range(x.size(1)):
            if i:
                P = P + q*I
            h = F[:,:,i:i+1]
            ph = P@h.mT
            gain = ph/(noise**2+h@ph)
            w = w+gain@(y[:,i:i+1]-cm[:,:,i:i+1]-h@w)
            P = P-gain@ph.mT
            P = (P+P.mT)/2
            if i+1 in checkpoints:
                result = model._prediction_result(gm+H@w, ((H@P)*H).sum(-1,keepdim=True))
                if q==0:
                    static = model.predict(grid.expand(len(x),-1,-1),x[:,:i+1],y[:,:i+1])
                    for key in ('mean','latent_var'):
                        t.testing.assert_close(result[key],static[key],atol=1e-8,rtol=1e-7)
                yield i+1,(result['mean'],result['latent_var'])
    return predict

def nf(sn):
    t.manual_seed(seed)
    net = Features(1)
    net.network = nn.Sequential(nn.Linear(1,24),nn.ReLU(),nn.Linear(24,32),
        nn.ReLU(),nn.Linear(32,24),nn.ReLU(),nn.Linear(24,3))
    clf = nn.Sequential(nn.Linear(4,20),nn.ReLU(),nn.Linear(20,len(X)))
    opt,adv = [t.optim.Adam(m.parameters(),lr=.002) for m in (net,clf)]
    def classify(h):
        return nn.functional.cross_entropy(clf(h).transpose(1,2),t.arange(len(X))[:,None].expand(-1,16))
    for _ in range(600):
        i,j = t.randperm(32).chunk(2)
        f,h = net(X[:,i]),net(X[:,j])
        w = t.linalg.solve(f.mT@f+1e-5*t.eye(4),f.mT@Y[:,i])
        w = w*(10/w.norm(dim=1,keepdim=True).clamp_min(10))
        opt.zero_grad()
        ((h@w-Y[:,j]).square().mean()-.01*classify(h)).backward()
        opt.step()
        adv.zero_grad()
        classify(h.detach()).backward()
        adv.step()
        if sn:
            with t.no_grad():
                for p in net.parameters():
                    if p.ndim==2:
                        p.div_((t.linalg.matrix_norm(p,2)/2).clamp_min(1))
    @t.no_grad()
    def predict(x,y):
        # Same RLS initialization as methods.neural_fly.model.predict.
        features = net(x)
        inverse = 1e6*t.eye(4).expand(len(x),4,4)
        weights = x.new_zeros(len(x),4,1)
        forgetting = FORGETTING
        for i,(phi,obs) in enumerate(zip(features.unbind(1),y.unbind(1)),1):
            row = phi[:,None,:]
            direction = inverse@row.mT
            gain = direction/(forgetting+row@direction)
            weights += gain@(obs[:,:,None]-row@weights)
            inverse = (inverse-gain@direction.mT)/forgetting
            if i in checkpoints:
                yield i,net(grid)@weights
    return predict

def rbf():
    logs = t.zeros(2,requires_grad=True)
    opt = t.optim.Adam([logs],lr=.05)
    def kernel(x,y):
        return (2*logs[0]-.5*((x-y.mT)/logs[1].exp()).square()).exp()
    def factor(x):
        return t.linalg.cholesky(kernel(x,x)+noise**2*t.eye(x.size(1)))
    for _ in range(160):
        opt.zero_grad()
        L = factor(X)
        loss = L.diagonal(dim1=1,dim2=2).log().sum()+.5*(Y*t.cholesky_solve(Y,L)).sum()
        loss.backward()
        opt.step()
    @t.no_grad()
    def predict(x,y):
        # Append one row to the Cholesky factor and whiten the innovation.
        L = x.new_empty(len(x),0,0)
        proj = x.new_empty(len(x),0,grid.size(1))
        residual = x.new_empty(len(x),0,1)
        var = (2*logs[0]).exp()
        for i in range(x.size(1)):
            u = x[:,i:i+1]
            v = t.linalg.solve_triangular(L,kernel(x[:,:i],u),upper=False)
            d = (var+noise**2-v.mT@v).sqrt()
            a = (kernel(u,grid)-v.mT@proj)/d
            b = (y[:,i:i+1]-v.mT@residual)/d
            L = t.cat([t.cat([L,t.zeros_like(v)],2),t.cat([v.mT,d],2)],1)
            proj = t.cat([proj,a],1)
            residual = t.cat([residual,b],1)
            if i+1 in checkpoints:
                yield i+1,(proj.mT@residual,var-proj.square().sum(1).unsqueeze(-1))
    return predict

checkpoints = (4,8,16,32)
r = grid.flatten().abs()
regions = dict(online=r<=1,extrapolation=r>1)
assert [int(a.sum()) for a in regions.values()]==[101,100]
for seed in (31,32,33):
    t.manual_seed(seed)
    train,test = data(40,2.),data(100,1.)
    source = Path('outputs/cubic_wide')/f'data{seed}.pt'
    if source.exists():
        old = t.load(source,weights_only=True)
        assert all(t.equal(a,b) for a,b in zip(test,old[1]))
    t.save((train,test),out/f'data{seed}.pt')
    _,X,Y,_ = train
    _,x,y,truth = test
    eps = t.randn_like(truth[:,25:-25])
    sides = t.randn(len(x),50,1)
    obs = truth+noise*t.cat([sides[:,:25],eps,sides[:,25:]],1)
    for name in ['PriorGP','PACOH','NF','RBFGP']:
        sn = False
        label = name
        print(seed,label,flush=True)
        predict = rbf() if name=='RBFGP' else nf(sn) if name=='NF' else prior(1 if name=='PriorGP' else 6,sn)
        if name in ('PriorGP','PACOH'):
            list(predict(x,y,0.))
        for n,prediction in predict(x,y):
            if name=='NF':
                mu = prediction
                assert t.isfinite(mu).all()
                if seed==31 and n==16:
                    curves[label] = (mu[0].flatten(),None)
                for region,mask in regions.items():
                    rows.append(dict(seed=seed,method=label,n=n,region=region,
                        RMSE=(truth-mu)[:,mask].square().mean().sqrt().item()))
                continue
            mu,v = prediction
            assert t.isfinite(mu+v).all() and v.min()>-1e-7
            sd = v.clamp_min(0).sqrt()
            if seed==31 and n==16:
                curves[label] = (mu[0].flatten(),sd[0].flatten())
            for region,mask in regions.items():
                def coverage(target,s):
                    return ((target-mu).abs()[:,mask]<=s[:,mask]*z).double().mean(1)
                latent = coverage(truth,sd)
                observed = coverage(obs,(sd.square()+noise**2).sqrt())
                rows.append(dict(seed=seed,method=label,n=n,region=region,
                    RMSE=(truth-mu)[:,mask].square().mean().sqrt().item(),
                    CE=(observed-levels).abs().mean().item(),
                    latentCE=(latent-levels).abs().mean().item(),
                    cover90=latent[:,17].mean().item(),sigma=sd[:,mask].mean().item()))
        pd.DataFrame(rows).to_csv(out/'scores.csv',index=False)
    if seed==31:
        example = x[0,:16],y[0,:16],truth[0]

t.save((example,curves),out/'example.pt')
df = pd.read_csv(out/'scores.csv')
summary = df.groupby(['region','n','method']).mean(numeric_only=True).drop(columns='seed')
summary.to_csv(out/'summary.csv')


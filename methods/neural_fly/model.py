"""Train the Wingrock DAIML baseline and score causal predictions."""
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Features(nn.Module):
    def __init__(self, inputs, rank=4):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(inputs,50),nn.ReLU(),nn.Linear(50,60),
                                     nn.ReLU(),nn.Linear(60,50),nn.ReLU(),nn.Linear(50,rank-1))

    def forward(self,x):
        return torch.cat((self.network(x),torch.ones_like(x[..., :1])),dim=-1)


def fit(x,y,epochs,seed,device):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    feature=Features(x.shape[-1]).double().to(device)
    classifier=nn.Sequential(nn.Linear(4,20),nn.ReLU(),nn.Linear(20,len(x))).double().to(device)
    optimizer=torch.optim.Adam(feature.parameters(),lr=.001)
    classifier_optimizer=torch.optim.Adam(classifier.parameters(),lr=.001)
    x,y=(torch.as_tensor(a,dtype=torch.float64,device=device) for a in (x,y))
    eye=torch.eye(4,dtype=x.dtype,device=device)
    if device=='cuda':
        torch.cuda.synchronize()
    start=time.perf_counter()
    updates=0
    for epoch in range(epochs):
        for task in rng.permutation(len(x)):
            indices=rng.permutation(x.shape[1])
            adapt,query=indices[:16],indices[16:]
            labels=torch.full((len(query),),int(task),device=device,dtype=torch.long)
            optimizer.zero_grad()
            phi=feature(x[task,adapt])
            coef=torch.linalg.solve(phi.T@phi+1e-5*eye,phi.T@y[task,adapt])
            coef=coef*torch.clamp(10/coef.norm().clamp_min(1e-12),max=1.)
            phi_query=feature(x[task,query])
            loss=(phi_query@coef-y[task,query]).square().mean()-.01*F.cross_entropy(classifier(phi_query),labels)
            loss.backward()
            optimizer.step()
            classifier_optimizer.zero_grad()
            F.cross_entropy(classifier(feature(x[task,query]).detach()),labels).backward()
            classifier_optimizer.step()
            with torch.no_grad():
                for parameter in feature.parameters():
                    if parameter.ndim==2:
                        parameter.mul_(torch.clamp(2/torch.linalg.matrix_norm(parameter,ord=2),max=1.))
            updates+=1
        print(f'DAIML epoch {epoch+1}/{epochs}',flush=True)
    if device=='cuda':
        torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    assert all(torch.isfinite(p).all() for p in feature.parameters())
    return feature.cpu().eval(),elapsed,updates


def predict(model,x,y):
    with torch.no_grad():
        features=model(torch.as_tensor(x,dtype=torch.float64)).numpy()
    covariance=np.eye(features.shape[1])*1e6
    weights=np.zeros(features.shape[1])
    predictions=np.empty(len(y))
    for i,(phi,obs) in enumerate(zip(features,y)):
        predictions[i]=phi@weights
        direction=covariance@phi
        variance=1+phi@direction
        weights+=direction*((obs-predictions[i])/variance)
        covariance-=np.outer(direction,direction)/variance
    return predictions


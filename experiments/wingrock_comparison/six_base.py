from six_train import *
from methods.neural_fly import model as nf
from scipy.optimize import minimize
torch.set_num_threads(1)
cfg=training.build_config()
noise0=float(cfg.stdM.item())
if __name__=='__main__':
    rng=np.random.default_rng(42020)
    a=rng.normal(1,cfg.std_a,(6,1))
    pair=generate(cfg,a,rng)
    x,y=pair[...,:2],pair[...,2]
    yn=y+rng.normal(0,noise0,300)
    right=np.stack(np.meshgrid(np.linspace(0,2.5,16)[1:],np.linspace(-6,6,40)),-1).reshape(-1,2)
    grid=np.stack((-right,right))
    plant=WingRock()
    plant.set_W(a)
    truth=np.stack([plant.uncertainty(g)[0].ravel() for g in grid])
    np.savez(ROOT/'test.npz',x=x,y=y,yn=yn,grid=grid,truth=truth,a=a)
    print(a.ravel(),noise0)
    data=tasks.dataset(cfg)
    for n in COUNTS:
        path=ROOT/f'base{n}.pt'
        if path.exists():continue
        x,y=[data[key][:n].astype(float) for key in ('x','yn')]
        xc,xs,yc,ys=x.mean((0,1)),x.std((0,1),ddof=1),y.mean(),y.std(ddof=1)
        x,y=(x-xc)/xs,(y-yc)/ys
        model,_,updates=nf.fit(x,y,round(3000/n),101,'cpu')
        xd,yd=[torch.tensor(v,device=training.device) for v in (x,y)]
        eye=torch.eye(750,device=xd.device,dtype=torch.double)
        noise=noise0/ys
        def objective(h):
            amp,length=np.exp(2*h)
            val=0
            for xb,yb in zip(xd.split(8),yd.split(8)):
                K=amp*torch.exp(-torch.cdist(xb,xb).square()/(2*length))
                L=torch.linalg.cholesky(K+(noise**2+1e-8)*eye)
                u=torch.linalg.solve_triangular(L,yb,upper=False)
                val=val+.5*u.square().sum()+L.diagonal(dim1=-2,dim2=-1).log().sum()
            return float(val)
        opt=minimize(objective,[0.,0.],method='L-BFGS-B',bounds=[(-3,3)]*2,options={'maxiter':40})
        print('fit',n,opt.success,opt.message,opt.x)
        torch.save(dict(state=model.state_dict(),stats=(xc.tolist(),xs.tolist(),float(yc),float(ys),float(noise)),h=opt.x.tolist(),updates=updates),path)

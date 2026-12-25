import gc
from pathlib import Path
from types import SimpleNamespace
import torch as t
from contextlib import nullcontext
from statistics import median
from time import perf_counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from methods.pacoh_svgd.model import PACOH, svgd_direction
from methods.pacoh_svgd.model import _weight_posterior

out = Path("outputs/cubic_pacoh40_em")

t.set_num_threads(1)
t.set_default_dtype(t.float64)
noise = .1
grid = t.linspace(-1.5, 1.5, 151)[None,:,None]
levels = t.arange(1,20)/20
z = 2**.5*t.erfinv(levels)


def data(n, radius):
    abc = t.tensor([1.,-.5,.5]) + .6*t.randn(n,1,3)
    x = radius*(2*t.rand(n,32,1)-1)
    def f(u):
        a,b,c = abc.split(1,-1)
        return ((a*u+b)*u+c)*u
    return abc,x,f(x)+noise*t.randn_like(x),f(grid)

def fit(seed,sn,em,X,Y,device,batch):
    t.manual_seed(seed)
    cfg = SimpleNamespace(dx=1,dy=1,dz=4,jitter=1e-6,dropout=0.,device='cpu',
        prior_mlp_width=[24,32,24],prior_std_rho=-1.5,n_particles=40,
        stdM=noise,spectral=sn,spectral_limit=2.)
    model = PACOH(cfg).to(device)
    opt = model.make_optimizer(.004)
    X,Y = X.to(device),Y.to(device)
    moments = {}
    for step in range(600):
        opt.zero_grad()
        for i in range(0,len(X),batch):
            u,v = X[i:i+batch],Y[i:i+batch]
            if em:
                # Identity normalization. Hold posterior fixed for five SVGD steps.
                mean,f = model.outputs(u)
                var = model.noise.square()
                if step % 5 == 0:
                    with t.no_grad():
                        w,L,_ = _weight_posterior(f,v-mean,var)
                        moments[i] = w,t.cholesky_inverse(L)
                w,S = moments[i]
                loss = ((v-mean-f@w).square().sum()+((f@S)*f).sum())/(2*var*(u.size(1)+1))
            else:
                loss = -model.log_target(u,v,len(u))[0].sum()
            loss.backward()
        # Full particle kernel after accumulating all task gradients.
        model.particles.grad = -svgd_direction(model.particles.detach(),-model.particles.grad)[0]
        opt.step()
        yield None
    yield model

def run_group(jobs, batch, probe=False, device='cuda'):
    # One CUDA stream per seed. Initialize serially so RNGs never race.
    streams = [t.cuda.Stream() for _ in jobs] if device == 'cuda' else [None]*len(jobs)
    runs = [fit(*job, device, batch) for job in jobs]

    def advance(count):
        for _ in range(count):
            for stream, run in zip(streams, runs):
                with t.cuda.stream(stream) if stream is not None else nullcontext():
                    next(run)
        if device == 'cuda':
            t.cuda.synchronize()

    advance(5 if probe else 600)
    if probe:
        times = []
        for _ in range(3):
            start = perf_counter()
            advance(5)
            times.append(perf_counter()-start)
        return 5*len(jobs)/median(times)
    return [next(run).cpu() for run in runs]


def budget():
    gc.collect()
    t.cuda.synchronize()
    t.cuda.empty_cache()
    free,total = t.cuda.mem_get_info()
    limit = int(.9 * (free-max(1024**3,total//5)))
    if limit <= 0:
        return 0
    t.cuda.set_per_process_memory_fraction(limit/total)
    t.cuda.reset_peak_memory_stats()
    return limit


def schedule(jobs, log):
    # Each variant has three independent seeds. Account for the last partial group.
    rates = {}
    if t.cuda.is_available():
        for batch in (40,20,10,5,2,1):
            for width in range(1,len(jobs)+1):
                limit = budget()
                if not limit:
                    break
                try:
                    rate = run_group(jobs[:width],batch,probe=True)
                except t.cuda.OutOfMemoryError:
                    rate = 0
                peak = t.cuda.max_memory_reserved()
                free,total = t.cuda.mem_get_info()
                safe = rate > 0 and peak <= limit and free >= max(1024**3,total//5)
                log.append(dict(sn=jobs[0][1],em=jobs[0][2],batch=batch,
                                parallel=width,steps_per_second=rate,
                                peak_MiB=peak/2**20,budget_MiB=limit/2**20,safe=safe))
                print(log[-1],flush=True)
                if not safe:
                    break
                rates[batch,width] = rate,peak
            # Stop profiling smaller batches after a clear throughput drop.
            current = [r for (b,_),(r,_) in rates.items() if b == batch]
            if current and max(current) < .85*max(r for r,_ in rates.values()):
                break
    pd.DataFrame(log).to_csv(out/'benchmark.csv',index=False)
    pending = jobs.copy()
    results = []
    while pending:
        choices = []
        for (batch,width),(rate,peak) in list(rates.items()):
            if width > len(pending):
                continue
            groups,tail = divmod(len(pending),width)
            seconds = groups*width/rate
            if tail:
                seconds += tail/rates[batch,tail][0]
            choices.append((600*seconds,peak,batch,width))
        if not choices:
            print('CPU fallback',pending[0][:3],flush=True)
            results.extend(run_group(pending[:1],40,device='cpu'))
            pending.pop(0)
            continue
        eta,peak,batch,width = min(choices)
        print('CUDA',pending[0][:3],batch,width,'estimated seconds',eta,flush=True)
        if budget() >= max(1,peak):
            try:
                models = run_group(pending[:width],batch)
            except t.cuda.OutOfMemoryError:
                pass
            else:
                results.extend(models)
                del pending[:width]
                continue
        # Try unprobed smaller batches if available memory drops mid-run.
        if batch > 1 and not any(b < batch for b,_ in rates):
            smaller = max(b for b in (1,2,5,10,20) if b < batch)
            rates[smaller,1] = rate/(2*width),0
        # Retain smaller widths and already completed seeds.
        rates = {k:v for k,v in rates.items() if k[0]!=batch or k[1]<width}
    return results


def train_all():
    log, datasets, models = [], {}, {}
    for seed in (31,32,33):
        t.manual_seed(seed)
        train,test = data(40,1.5),data(100,1.)
        t.save((train,test),out/f'data{seed}.pt')
        datasets[seed] = train,test,test[-1]+noise*t.randn_like(test[-1])
    for name in ['PACOH','EM']:
        for sn in [False,True]:
            jobs = [(seed,sn,name=='EM',train[1],train[2])
                    for seed,(train,_,_) in datasets.items()]
            for job,model in zip(jobs,schedule(jobs,log)):
                seed = job[0]
                models[seed,name,sn] = model
                t.save(model.state_dict(),out/f'{seed}_{name}_{int(sn)}.pt')
    return datasets,models


def main():
    out.mkdir(exist_ok=True,parents=True)
    datasets,models = train_all()
    rows, curves = [], {}

    regions = dict(all=grid.flatten()<=2,inner=grid.flatten().abs()<=1,outer=grid.flatten().abs()>1)
    for seed,(_,test,obs) in datasets.items():
        _,x,y,truth = test
        for name in ['PACOH','EM']:
            for sn in [False,True]:
                label = name+(' + SN' if sn else '')
                model = models[seed,name,sn]
                @t.no_grad()
                def predict(x,y):
                    parts = [model.predict(grid.expand(len(u),-1,-1),u,v)
                             for u,v in zip(x.split(10),y.split(10))]
                    return tuple(t.cat([p[key] for p in parts]) for key in ('mean','latent_var'))
                for n in [4,8,16,32]:
                    mu,v = predict(x[:,:n],y[:,:n])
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
    print(summary.loc[('all',32)].round(4))
    colors = dict(PACOH='#007486',EM='#d75825')
    fig,axes = plt.subplots(3,3,figsize=(12,9),sharex=True)
    for row,region in zip(axes,['all','inner','outer']):
        for ax,key in zip(row,['RMSE','CE','latentCE']):
            for label,g in df[df.region==region].groupby('method'):
                if key!='RMSE' and label.startswith('NF'):
                    continue
                s = g.groupby('n')[key]
                a,b = s.mean(),s.std()
                color = colors[label.split()[0]]
                ax.plot(a.index,a,'--o' if '+' in label else '-o',color=color,label=label,ms=4)
                ax.fill_between(a.index,a-b,a+b,color=color,alpha=.07)
            if key=='RMSE':
                ax.set_yscale('log')
            ax.set(title=region.title()+' / '+key,xticks=[4,8,16,32])
            ax.grid(alpha=.2)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=4)
    fig.tight_layout(rect=(0,0,1,.95))
    fig.savefig(out/'comparison.png',dpi=200)
    df['sn'] = df.method.str.endswith('SN')
    keys = ['seed','sn','region','n']
    metrics = ['RMSE','CE','latentCE']
    def scores(name):
        return df[df.method.str.startswith(name)].set_index(keys)[metrics]
    delta = scores('EM')-scores('PACOH')
    delta.to_csv(out/'em_minus_pacoh.csv')
    def wins(values):
        return int((values<0).sum())
    stats = delta.groupby(level=['sn','region','n']).agg(['mean','std',wins])
    stats.to_csv(out/'paired_summary.csv')
    print(stats.xs(('all',32),level=('region','n')).to_string())


if __name__ == '__main__':
    main()


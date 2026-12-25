"""Wingrock full-trajectory Neural-Fly experiment."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from common.serialization import load_legacy
from methods.neural_fly.model import fit,predict

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',type=Path,default=ROOT/'reference_sources/full_bayesian/data/dataset.pkl')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/wingrock_comparison/neural_fly_500x750')
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--seed',type=int,default=101)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args()
    torch.set_num_threads(1)
    with args.dataset.open('rb') as stream:
        data=load_legacy(stream,'full_bayesian')
    train,test=data['train'],data['test']
    assert train['x'].shape[:2]==(500,750) and test['x'].shape[:2]==(50,250)
    x,y=train['x'].astype(float),train['yn'].astype(float)
    xc,xs=x.mean((0,1)),x.std((0,1)).clip(1e-6)
    yc,ys=y.mean(),y.std()
    model,train_seconds,updates=fit((x-xc)/xs,(y-yc)/ys,args.epochs,args.seed,args.device)
    args.output.mkdir(parents=True,exist_ok=True)
    torch.save(dict(state=model.state_dict(),xc=xc.tolist(),xs=xs.tolist(),yc=float(yc),ys=float(ys)),args.output/'model.pt')
    start=time.perf_counter()
    means=[predict(model,(x-xc)/xs,(y.ravel()-yc)/ys)*ys+yc for x,y in zip(test['x'],test['yn'])]
    evaluation_seconds=time.perf_counter()-start
    truth=test['y'][...,0]
    assert np.isfinite(means).all()
    summary=dict(method='Neural-Fly DAIML',RMSE=float(np.sqrt(np.mean((np.asarray(means)-truth)**2))),
                 points=truth.size,training_seconds=train_seconds,evaluation_seconds=evaluation_seconds,
                 updates=updates,epochs=args.epochs,seed=args.seed,training_device=args.device,
                 evaluation_device='cpu',dataset=str(args.dataset))
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    with (args.output/'trajectory_01.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['time','truth','mean'])
        writer.writerows(zip(np.asarray(test['t'][0]).ravel(),truth[0],means[0]))
    print(summary)

if __name__=='__main__':
    main()


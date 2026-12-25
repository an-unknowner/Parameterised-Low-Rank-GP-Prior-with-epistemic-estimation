from six_train import ROOT,sn
if __name__=='__main__':
    assert (ROOT/'training.npz').exists()
    for r in (6,8,12):
        print('rank',r,flush=True)
        sn.RESULT=ROOT/f'rank{r}'
        sn.train(feature_rank=r)

import left_halfplane_task_count as tasks
import left_halfplane_spectral as sn
from left_halfplane_terminal_grid import *
ROOT=OUT.parent/'six_sn64'
ROOT.mkdir(exist_ok=True)
tasks.OUT=sn.RESULT=ROOT
sn.WIDTH=64
def independent(self,std_a):
    return np.random.normal(1,std_a,(6,1))
from methods.full_bayesian.data import Data_Gen_sin
Data_Gen_sin.set_a=independent
if __name__=='__main__':
    cfg=training.build_config()
    print(ROOT,cfg.std_a,training.device,flush=True)
    tasks.dataset(cfg)
    with np.load(ROOT/'training.npz') as f:
        print(f['a'].shape,f['a'].std(),(f['x'][...,0]>=0).sum(),flush=True)
        assert np.isfinite(f['x']).all() and np.linalg.matrix_rank(f['a'].reshape(200,6))==6
    sn.train()


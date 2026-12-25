from pathlib import Path
import ast
import shutil
import re
import hashlib

root=Path(__file__).resolve().parents[1]
old=root.parent/'wingrock全贝叶斯全预测'
src=old/'jgcd_experiments'
dest=root/'experiments/wingrock_comparison'
outputs=root/'outputs/wingrock_comparison'
reference=root/'reference_sources/full_bayesian/data/dataset.pkl'
if hashlib.sha256(reference.read_bytes()).digest()!=hashlib.sha256((old/'data/dataset.pkl').read_bytes()).digest():
    shutil.copyfile(old/'data/dataset.pkl',root/'reference_sources/full_bayesian/data/wingrock_comparison.pkl')
    raise RuntimeError('Reference data differ. Use the copied wingrock_comparison.pkl for the matched comparison.')
for name in ['wingrock_500_full','wingrock_streaming','wingedcone_control_100s_500','wingedcone_control_100s_500tasks_corrected_fair','整理图件']:
    shutil.copytree(src/name,outputs/name,dirs_exist_ok=True)
for name in ['flight_101.pkl','flight_101_500train_50val.pkl']:
    f=src/'trajectory_v3'/name
    if f.exists():
        folder=root/'outputs/wingedcone_control/data'
        folder.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,folder/name)

def code(name):
    return (src/name).read_text(encoding='utf-8-sig')

def functions(name,names):
    content=code(name)
    return '\n\n'.join(ast.get_source_segment(content,f) for f in ast.parse(content).body
                      if isinstance(f,ast.FunctionDef) and f.name in names)

helper='''from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import cholesky, solve_triangular
from threadpoolctl import threadpool_limits

threadpool_limits(1)
Q=np.linspace(0,1,20)
OUT=Path(__file__).resolve().parents[2]/"outputs/wingrock_comparison"
'''
helper+=functions('comparison_v2.py',{'save','rbf'})
helper+='\n\n'+functions('trajectory_v3.py',{'lowrank_online','rbf_online'}).replace('b.rbf','rbf')
(dest/'evaluation.py').write_text(helper,encoding='utf-8')
t=code('prior_pacoh_timing.py')
start=t.index('ROOT=')
end=t.index('from methods.pacoh_svgd.adapter')
t=t[:start]+'''from common.serialization import load_legacy
ROOT=Path(__file__).resolve().parents[2]
DATASET=ROOT/'reference_sources/full_bayesian/data/dataset.pkl'
with DATASET.open('rb') as stream:
    data=load_legacy(stream,'full_bayesian')['train']
'''+t[end:]
t=t.replace("OUT=Path(__file__).parent/'prior_pacoh_timing'","OUT=ROOT/'outputs/wingrock_comparison/prior_pacoh_timing'").replace('OUT.mkdir(exist_ok=True)','OUT.mkdir(parents=True,exist_ok=True)')
(dest/'prior_pacoh_timing.py').write_text(t,encoding='utf-8')
for name in ['wingrock_500_long.py','wingrock_streaming.py']:
    content=code(name)
    header='from pathlib import Path\nimport sys\nsys.path.insert(0,str(Path(__file__).resolve().parents[2]))\n'
    content=header+content.replace('import comparison_v2 as b','import evaluation as b').replace('from trajectory_v3 import','from evaluation import').replace('from data import Data_Gen_rand','from models.wingrock.dataset import Data_Gen_rand').replace("with (t.ROOT/'data/dataset.pkl').open('rb') as stream:","with t.DATASET.open('rb') as stream:").replace("test=pickle.load(stream)['test']","test=t.load_legacy(stream,'full_bayesian')['test']").replace("full='--full' in sys.argv or alternate","full=True")
    (dest/name).write_text(content,encoding='utf-8')


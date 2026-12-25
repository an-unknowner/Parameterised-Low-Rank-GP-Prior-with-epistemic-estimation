from pathlib import Path
import shutil
root=Path(__file__).resolve().parents[1]
old=root.parent/'wingrock全贝叶斯全预测/jgcd_experiments'
assets=root.parents[1]/'flight dynamics/wingedcone'
model=root/'models/wingedcone'
model.mkdir(exist_ok=True)
for name in ('earth','geometry','aerodynamics','utils','winged_cone_6dof'):
    body=(assets/(name+'.py')).read_text(encoding='utf-8-sig')
    for dependency in ('earth','geometry','aerodynamics'):
        body=body.replace(f'from {dependency} import ',f'from .{dependency} import ')
    body=body.replace('import utils','from . import utils')
    body=body.replace('dot_V = 0.','dot_V = (-g*np.sin(gamma) + (T*np.cos(beta)*np.cos(alpha)-D)/self.m)*flag_v_dynamic')
    (model/(name+'.py')).write_text(body,encoding='utf-8')
dest=root/'experiments/wingedcone_control'
dest.mkdir(exist_ok=True)
body=(old/'wingedcone_control_experiment.py').read_text(encoding='utf-8-sig')
body=body.replace('ROOT = HERE.parent\nPAPER_CODE = ROOT.parent / "paper_code"','ROOT = HERE.parents[1]\nPAPER_CODE = ROOT')
body=body.replace('import trajectory_v3 as trajectory  # noqa: E402','from models.wingedcone import winged_cone_6dof as aircraft  # noqa: E402')
body=body.replace('trajectory.aircraft_module()','aircraft')
body=body.replace('HERE / "trajectory_v3" / "flight_101.pkl"','ROOT / "outputs/wingedcone_control/data/flight_101.pkl"')
body=body.replace('OUT = HERE / args.output_name','OUT = ROOT / "outputs/wingedcone_control" / args.output_name')
(dest/'run.py').write_text(body,encoding='utf-8')
for name in ('wingedcone_control','wingedcone_control_100s_500','wingedcone_control_100s_500tasks_corrected_fair'):
    shutil.copytree(old/name,root/'outputs/wingedcone_control'/name,dirs_exist_ok=True)
    if name!='wingedcone_control':
        wrong=root/'outputs/wingrock_comparison'/name
        if wrong.is_dir():
            assert wrong.resolve().parent==(root/'outputs/wingrock_comparison').resolve()


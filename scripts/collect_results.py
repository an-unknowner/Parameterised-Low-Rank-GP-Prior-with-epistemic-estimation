from pathlib import Path
import shutil

outputs = Path(__file__).resolve().parents[1] / 'outputs'
destination = outputs / '结果汇总'
wingrock = outputs / 'wingrock_comparison'
groups = {
    'Wingrock/完整训练_GP': wingrock / 'wingrock_500_full',
    'Wingrock/完整训练_NeuralFly': wingrock / 'neural_fly_500x750',
    'Wingrock/长轨迹在线预测': wingrock / 'wingrock_streaming',
    '图件': wingrock / '整理图件',
    'Wingedcone/原始闭环组': outputs / 'wingedcone_control/wingedcone_control',
    'Wingedcone/100秒_正式组': outputs / 'wingedcone_control/wingedcone_control_100s_500tasks_corrected_fair',
    'Wingedcone/100秒_数据不足基线': outputs / 'wingedcone_control/wingedcone_control_100s_500',
}
for target, source in groups.items():
    shutil.copytree(source, destination / target, dirs_exist_ok=True)
for name in ('report.html','summary.csv','trajectory_comparison.pdf','trajectory_comparison.png'):
    shutil.copy2(wingrock / name, destination / 'Wingrock' / name)

links = [
    ('Wingrock 三方法主报告','Wingrock/report.html','500 条训练轨迹，每条 750 点。附同轨迹预测图和 RMSE、CE、耗时。'),
    ('Wingrock 主结果 CSV','Wingrock/summary.csv','Prior GP、RBF GP、Neural-Fly 的汇总数值。'),
    ('Wingrock 长轨迹在线预测','Wingrock/长轨迹在线预测/report.html','4096 点实验的在线耗时和逐点记录。'),
    ('Wingrock 长轨迹精度 CSV','Wingrock/长轨迹在线预测/accuracy.csv','整体和分段 RMSE、CE。'),
    ('Wingedcone 正式组','Wingedcone/100秒_正式组/report.md','100 秒闭环正式结果。'),
    ('Wingedcone 数据不足基线','Wingedcone/100秒_数据不足基线/report.md','相同时长的 50 任务基线。'),
    ('Wingedcone 原始闭环组','Wingedcone/原始闭环组/report.md','已保留的原始闭环报告。'),
    ('整理图件','图件/图件说明.html','可直接查看现有图件及其统计口径。'),
]
assert all((destination / path).is_file() for _, path, _ in links)
body = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>实验结果汇总</title>'
        '<style>body{max-width:780px;margin:40px auto;padding:0 20px;font:16px/1.65 sans-serif}li{margin:12px 0}</style>'
        '<h1>实验结果汇总</h1><ul>')
for title,path,description in links:
    body += f'<li><a href="{path}">{title}</a><br>{description}</li>'
(destination / '总览.html').write_text(body+'</ul></html>',encoding='utf-8')
print(f'Verified {len(links)} report links.')
from update_results_overview import update
update()


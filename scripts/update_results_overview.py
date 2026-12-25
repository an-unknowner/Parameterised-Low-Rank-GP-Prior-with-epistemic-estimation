"""Extend the overview using stored experiment results."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / 'outputs/结果汇总'
MARK = '<!-- experiment-overview-figures -->'
HEADER = '<meta charset="utf-8"><style>body{max-width:900px;margin:40px auto;padding:0 20px;font:16px/1.65 sans-serif}img{max-width:100%}</style><p><a href="../总览.html">返回总览</a></p>'


def save(fig, stem):
    fig.tight_layout()
    fig.savefig(ROOT / f'{stem}.pdf')
    fig.savefig(ROOT / f'{stem}.png', dpi=220)
    plt.close(fig)


def sections():
    stream = ROOT / 'Wingrock/长轨迹在线预测'
    data = pd.read_csv(stream / 'accuracy_pointwise.csv')
    q = np.linspace(0, 1, 20)
    fig, ax = plt.subplots(figsize=(4.3, 3.6))
    ax.plot([0, 1], [0, 1], 'k:', label='Ideal')
    captions = []
    for method, group in data.groupby('method'):
        pit = np.clip(group.pit.to_numpy(), np.nextafter(0.,1.), np.nextafter(1.,0.))
        observed = (pit[:, None] <= q).mean(0)
        ce = np.abs(observed-q).mean()
        captions.append(f'{method} CE = {ce:.5f}')
        ax.plot(q, observed, 'o-', ms=3, label=f'{method} (CE={ce:.5f})')
    ax.set(xlabel='Nominal percentile', ylabel='Empirical frequency', aspect='equal')
    ax.legend(frameon=False)
    save(fig, 'Wingrock_分布校准')

    bins = pd.read_csv(stream / 'summary.csv').pivot(index='history',columns='method',values='median_ms')
    n = bins.index[bins['Prior GP'] < bins['RBF GP']][0]
    earlier = bins.index[bins.index < n]
    prev = earlier[-1] if len(earlier) else None
    p,r = bins.loc[n,['Prior GP','RBF GP']]
    lower_note = f'约 {prev} 个历史样本时 RBF GP 仍更快。' if prev is not None else ''
    case = ROOT / 'Wingedcone/100秒_正式组'
    fig, axes = plt.subplots(2, 1, figsize=(7,4.5),sharex=True)
    for file,label,style in [('no_pacoh_timeseries.csv','Without PACOH','--'),('pacoh_timeseries.csv','PACOH','-')]:
        a = pd.read_csv(case / file)
        axes[0].plot(a.t,a.attitude_error_norm_deg,style,label=label,linewidth=.9)
        axes[1].plot(a.t,a.prediction_error_norm,style,label=label,linewidth=.9)
    axes[0].set_ylabel('Attitude error norm (deg)')
    axes[1].set(xlabel='Time (s)',ylabel='Prediction error norm (rad/s²)')
    axes[0].legend(frameon=False)
    save(fig,'Wingedcone_100秒对比')
    paths=['Wingrock_分布校准.png','图件/03_预测时间_逐点在线.png','Wingedcone_100秒对比.png',
           'Wingedcone/100秒_正式组/no_pacoh_trajectory_3d.png','Wingedcone/100秒_正式组/pacoh_trajectory_3d.png']
    assert all((ROOT / path).is_file() for path in paths)
    return f"""<section>
<h2>Wingrock 分布校准</h2>
<p>使用三条 4096 点长轨迹的全部 {len(data)//2:,} 个测试点。对角线代表理想校准。{'，'.join(captions)}。</p>
<img src="{paths[0]}" alt="Prior GP 和 RBF GP 的分位数校准曲线" style="width:440px;max-width:100%">
<p><a href="Wingrock_分布校准.pdf">校准图 PDF</a></p>
<h2>Wingrock 在线速度交叉</h2>
<p>在已有计时档位中，约 <b>{n} 个历史样本</b>时，Prior GP 的单步预测加更新时间中位数首次更低，为 <b>{p:.3f} ms</b>，RBF GP 为 <b>{r:.3f} ms</b>。{lower_note}该观察来自 CPU 单线程，以该档位附近的样本窗口统计。图中仅显示预测部分。</p>
<img src="{paths[1]}" alt="Wingrock 逐点在线预测耗时" style="width:440px;max-width:100%">
<h2>Wingedcone 100 秒闭环对比</h2>
<p>正式组的 PACOH 与无 PACOH 方法对比。上面板为姿态跟踪误差范数，下面板为角加速度预测误差范数。</p>
<img src="{paths[2]}" alt="Wingedcone 100 秒误差对比" style="width:100%">
<p><a href="Wingedcone_100秒对比.pdf">对比图 PDF</a></p>
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px">
<figure style="margin:0"><img src="{paths[3]}" alt="无 PACOH 三维轨迹" style="width:100%"><figcaption>无 PACOH</figcaption></figure>
<figure style="margin:0"><img src="{paths[4]}" alt="PACOH 三维轨迹" style="width:100%"><figcaption>PACOH</figcaption></figure>
</div></section>"""


def update():
    page = ROOT / '总览.html'
    body = page.read_text(encoding='utf-8').split(MARK, 1)[0].removesuffix('</html>')
    wingrock, wingedcone = sections().split('<h2>Wingedcone 100 秒闭环对比</h2>', 1)
    # These pages sit one level below the overview. Keep asset links relative.
    def rebase(html):
        return html.replace('src="', 'src="../').replace('href="', 'href="../')

    (ROOT/'Wingrock/校准与在线耗时.html').write_text(
        HEADER + rebase(wingrock) + '</section>', encoding='utf-8')
    detail = ['<h1>Wingedcone 长轨迹通道对比</h1>',
              '<p>现有长轨迹闭环记录包含 PriorGP（无 PACOH）和 PriorGP + PACOH 两种方法。每条曲线与该方法自身闭环轨迹上的参考或仿真真值对齐。两种方法的控制动作会改变状态轨迹。</p>']
    for group in ('100秒_正式组','100秒_数据不足基线'):
        case = ROOT/'Wingedcone'/group
        traces = [(pd.read_csv(case/file),label,color) for file,label,color in
                  [('no_pacoh_timeseries.csv','PriorGP','#0072B2'),('pacoh_timeseries.csv','PriorGP + PACOH','#D55E00')]]
        detail.append(f'<h2>{group}</h2>')
        for axis,angle,title in [('p','roll','滚转'),('q','pitch','俯仰'),('r','yaw','偏航')]:
            fig, axes = plt.subplots(2,1,figsize=(7,4.2),sharex=True)
            for frame,label,color in traces:
                tracking = np.rad2deg(frame[f'{angle}_rad']-frame[f'{angle}_ref_rad'])
                error = frame[f'pred_{axis}_dot']-frame[f'true_{axis}_dot']
                axes[0].plot(frame.t,tracking,label=label,color=color,linewidth=.85)
                axes[1].plot(frame.t,error,label=label,color=color,linewidth=.85)
            axes[0].set_ylabel('Tracking error (deg)')
            axes[1].set(xlabel='Time (s)',ylabel='Acceleration error (rad/s²)')
            axes[0].legend(frameon=False)
            stem=f'Wingedcone_{group}_{axis}'
            save(fig,stem)
            detail.append(f'<h3>{title}通道</h3><img src="../{stem}.png" alt="{title}跟踪与预测误差"><p><a href="../{stem}.pdf">PDF</a></p>')
        detail.append(f'<p><a href="{group}/report.md">原实验报告</a></p>')
    detail.append(rebase('<h2>正式组的整体误差与三维轨迹</h2>'+wingedcone))
    (ROOT/'Wingedcone/长轨迹通道对比.html').write_text(HEADER+''.join(detail),encoding='utf-8')
    nav = '<ul><li><a href="Wingrock/校准与在线耗时.html">Wingrock 分布校准与在线耗时</a></li><li><a href="Wingedcone/长轨迹通道对比.html">Wingedcone 长轨迹分通道对比</a></li></ul>'
    page.write_text(body + MARK + nav + '</html>', encoding='utf-8')


if __name__ == '__main__':
    update()


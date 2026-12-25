from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[2]/'outputs/wingrock_comparison/six_sn64'
df=pd.read_csv(root/'summary.csv')
counts=df.N.unique()
assert len(df)==96 and counts[-1]==200
metrics=list(df.columns[4:])
labels=['轨迹 RMSE','轨迹 CE','网格 RMSE','网格 CE']
regions=['Inside R','Outside R']
def table(s):
    html='<table><tr><th>训练轨迹数</th><th>方法</th>'+''.join(f'<th>{l}</th>' for l in labels)+'</tr>'
    for n,g in s.groupby('N'):
        for _,row in g.iterrows():
            html+=f'<tr><td>{n}</td><td>{row.method}</td>'
            for m in metrics:
                style=' class="best"' if row[m]==g[m].min() else ''
                html+=f'<td{style}>{row[m]:.5f}</td>'
            html+='</tr>'
    return html+'</table>'
def conclusion(g):
    result=[]
    for m,l in zip(metrics,labels):
        wins=g.loc[g.groupby('N')[m].idxmin()].method.value_counts()
        text='、'.join(f'{k} {v} 档' for k,v in wins.items())
        result.append(f'<li>{l} 最低的档数为 {text}。</li>')
    return '<ul>'+''.join(result)+'</ul>'
html="""<!doctype html><meta charset="utf-8"><title>Wingrock 六项独立拉偏</title>
<style>body{max-width:1200px;margin:40px auto;padding:0 3%;font:16px/1.7 system-ui;color:#162e46}h1,h2{letter-spacing:.02em}h2{border-top:2px solid #147971;padding-top:16px;margin-top:40px}table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse}td,th{padding:6px;text-align:right;border-bottom:1px solid #dee5ec}tr:nth-child(4n+2){border-top:2px solid #698593}.best{background:#def6ef;color:#006658;font-weight:bold}img{width:100%}select{font:inherit;padding:4px 12px}summary{cursor:pointer;color:#126b67}a{color:#126b67}</style>
<h1>Wingrock 六项独立拉偏下的在线辨识</h1>
<p>每条训练轨迹独立抽取六个倍率 aᵢ = 1 + εᵢ，εᵢ 独立服从 N(0, 0.5²)，全程固定。训练集 200 × 750，六档取同一数据集前 N 条。测试采用相同参数、共享测量噪声的一对镜像轨迹，左右各自从头辨识。所有指标越低越好，表内绿色标出每档最小值。</p>
<h2>沿轨迹预测 Δ(θ, p)</h2>
<p>左列为区内 θ &lt; 0，右列为区外 θ &gt; 0。黑线为无噪声真值，彩色虚线为读入当步测量前的预测。每一步使用实测状态，未作状态自由滚动预测。</p>
<label>训练轨迹数 <select onchange="document.getElementById('tr').src='trace'+this.value+'.png'">"""
html+=''.join(f'<option>{n}</option>' for n in counts[::-1])+'</select></label><img id="tr" src="trace200.png">'
html=html.replace('onchange="','onchange="document.getElementById(&quot;err&quot;).src=&quot;errors&quot;+this.value+&quot;.png&quot;;')
html+='<details><summary>逐步误差与不确定性（第 51–300 步）</summary><p>阴影为预测标准差的两倍，PACOH 含粒子间方差。各子图纵轴独立。</p><img id="err" src="errors200.png"></details>'
for start in [51,1]:
    html+=f'<h2>样本量与预测表现 · 第 {start}–300 步</h2><img src="curves{start}.png">'
    for r,title in zip(regions,['区内','区外']):
        g=df.query('region==@r and start==@start')
        html+=f'<h3>{title}</h3>'+conclusion(g)+table(g[g.N==200])+'<details><summary>查看六档结果</summary>'+table(g)+'</details>'
html+="""
<h2>指标与复现实验</h2>
<p>轨迹 RMSE 对时间点计算，单位为 deg/s²。轨迹 CE 取真值在预测分布下的累计概率，再计算其经验分布与均匀分布在 20 个等距分位点上的平均绝对偏差。网格指标在每步观测更新后，分别对每侧 600 个点计算，再对时间求平均。网格为 |θ| ∈ [1/6, 2.5]、p ∈ [−6, 6] 的 15 × 40 点。第 51 步起统计仍保留前 50 步辨识信息。</p>
<p>Prior GP 与 PACOH-GP 均用四层宽 64、秩 4，均值网络和特征网络谱范数上限分别为 4 和 2。训练 3000 步，每批最多 50 条。PACOH 使用 10 个等权粒子，初始协方差加 0.5I，不用超先验和 EM，CE 使用混合分布的累计概率。RBF GP 用全部训练点最大化各任务边际对数似然之和。NF 采用原 DAIML 网络 50/60/50、谱范数上限 2、秩 4，每档 3000 次更新。</p>
<p>所有 CE 均针对无噪声 Δ。NF 用 RLS 协方差乘已知测量噪声方差构造高斯预测，未计入特征建模误差。各方法均只用每档训练数据做标准化。数据种子 2026，模型种子 101，测试种子 42020。单种子、单对轨迹的结果无法估计跨任务波动。区内外沿用训练偏向的半平面划分，训练点也有部分落在右侧。</p>
<p>在 experiments/wingrock_comparison 依次运行 six_train.py、six_base.py、six_eval.py、six_report.py。</p>"""
html+=' · '.join(f'<a href="{k}.csv">{v}</a>' for k,v in zip(['summary','trajectory','by_step','norms'],['汇总','轨迹预测','逐步网格指标','谱范数']))
(root/'report.html').write_text(html,encoding='utf8')
print(df.query('start==51 and N==200').round(5).to_string(index=False))
for r in regions:
    s=df.query('start==51 and region==@r')
    for m in metrics: print(r,m,s.loc[s.groupby('N')[m].idxmin()].method.tolist())


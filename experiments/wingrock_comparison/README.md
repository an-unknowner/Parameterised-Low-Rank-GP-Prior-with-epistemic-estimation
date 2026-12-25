# Wingrock 完整轨迹对比

在 paper_code 根目录运行以下入口。数据默认读取 reference_sources/full_bayesian/data/dataset.pkl，共 500 条训练轨迹，每条 750 点，以及原 50 条测试轨迹。

| 脚本 | 功能 |
|---|---|
| `experiments/wingrock_comparison/run.py` | 训练和评价 Neural-Fly DAIML。默认 3 轮，每轮依次覆盖全部随机排序的训练任务。 |
| `experiments/wingrock_comparison/wingrock_500_long.py` | 500 × 750 的联合 Prior GP 与精确 RBF GP 对比，保存 200、1000、2000、3000 步检查点。 |
| `experiments/wingrock_comparison/wingrock_streaming.py` | 使用保存模型测量长轨迹在线耗时。传入 `--score` 时只计算长轨迹精度。 |
| `experiments/wingrock_comparison/plot.py` | 从现有逐点结果生成三方法对比图。 |

结果位于 `outputs/wingrock_comparison/`。Neural-Fly 网络及训练实现位于 `methods/neural_fly/model.py`。GP 使用现有 `methods/pacoh_svgd` 的低秩模板与似然。Neural-Fly 提供点预测，因此 CE 留空。

Wingedcone 闭环入口位于 `experiments/wingedcone_control/run.py`。结果位于 `outputs/wingedcone_control/`，同为 100 秒的 50 任务数据不足基线单独保留。

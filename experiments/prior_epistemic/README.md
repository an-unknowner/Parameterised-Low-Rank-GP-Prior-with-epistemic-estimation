# 先验认知不确定性学习

当前方法 `full_bayesian`，对应 `methods/full_bayesian/method.py`；论文对应关系见根目录 docs/paper_mapping.md。

从项目根目录运行：
```powershell
python experiments/prior_epistemic/run.py --action all --config smoke --run-id smoke
python experiments/prior_epistemic/run.py --action data --run-id experiment01
python experiments/prior_epistemic/run.py --action train --run-id experiment01
python experiments/prior_epistemic/run.py --action predict --run-id experiment01
python experiments/prior_epistemic/run.py --action plot --run-id experiment01
```

all 执行生成、训练、预测，plot 单独绘图。epistemic 单独运行原网络采样不确定性分析。
查看完整配置：`--action config`。重复训练请换 run-id。对比方法新建方法包，实现接口并注册到 experiment.json。
比较方法时用 `--dataset` 复用相同数据，统一随机种子、辨识区间和计算预算。

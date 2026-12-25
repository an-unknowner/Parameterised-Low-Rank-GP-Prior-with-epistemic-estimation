# 论文与代码对应关系

依据：`../../../论文/正文/正文v1/main.tex`，整理时读取本地正文。附录没有规定目录树或代码命名格式；本结构按附录算法层次和论文配套代码复现需求设计。

| 论文内容 / LaTeX 标签 | 整理后位置 | 用途 |
| --- | --- | --- |
| 附录 A `app:low_rank_training` | methods/separated/prior_learn.py、common/gp_prior_learn/utils.py | 轨迹级低秩似然与矩阵运算 |
| 附录 B `app:variational_training` | methods/full_bayesian/learner.py、methods/full_bayesian/bayesian_prior_learn.py | 网络重参数采样、KL、两阶段优化 |
| 在线系数后验 | methods/separated/prior_learn.py、methods/full_bayesian/bayesian_prior_learn.py 的 identify_parameters | 固定维数参数后验 |
| 先验学习效果验证 | experiments/prior_learning | 分离训练、辨识和预测 |
| 历史数据支持程度与认知不确定性 | experiments/prior_epistemic | 贝叶斯网络训练与采样分析 |
| 系统与数据 | models/wingrock、methods/*/data.py | 共享动力学，保留原数据生成设置 |

## 已确认的论文—实现差异（此次不改变算法）

1. 附录 A 写的是边际轨迹似然；当前分离方法 loglik 先用完整轨迹辨识 theta，再用同一轨迹计算后验条件似然。因此不能声称其训练目标严格实现论文边际似然。
2. 附录 B 写的是边际似然 ELBO；当前全贝叶斯第二阶段 loss 默认 identify_first=True，同样先辨识再评价。Stage 1 保留其原边际似然路径。
3. 论文变分参数包括 mu 和 rho；当前 main.py 默认 stage2_train_param_means=False，仅优化 rho。原 README 曾写默认开启，但当前代码为 False，本整理以代码为准。可以通过 JSON 显式开启，不能将旧存档说成开启后的结果。
4. 论文认知指标为归一化条件预测均值、方差的跨样本离散度之和；原 traj_epistemic_gmm 明确不做在线辨识，旧 var_epi 等分量不可直接等同于论文的 U_epi，也不能等同于总预测方差。
5. 全贝叶斯 Stage 1 原噪声路径使用 diag(stdM)，Stage 2 使用 diag(stdM.square())；保留原实现，后续论文数值对齐应统一审查单位。
6. 论文要求低秩计算；当前实现仍构造部分观测空间噪声矩阵，未在此次整理中验证其整体内存/时间复杂度。

两实验按研究问题划分，不把 WingRock 写进实验名称；模型变化通过 registry 与数据接口承接。
若需要严格对齐论文目标，应作为新的方法版本/实验配置实现并重新训练，不能用旧结果替代。

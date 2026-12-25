# PACOH-SVGD 低秩 GP

本目录新增独立方法 `pacoh_svgd`，在 `prior_epistemic` 实验中注册。原有方法默认值保持原样。`adapter.py` 复用 full_bayesian.build_args，`model.py` 直接复用已有 MLP、BfnKer 和 P0 参数化；wingrock 复用原有 Data_Gen。三次函数数据适配器移植原有 DataGen 的采样公式，避免其 TkAgg 和顶层模块导入副作用。

## 公式与实现

依据 Rothfuss et al. (2021) 第 5.2 节、算法 1、公式 (6)-(7)：

- GP 均值和低秩特征网络均沿用四层 GELU MLP，宽度为输入维数乘 32。
- 函数核为 `Phi(x) P0 Phi(x')^T`，P0 为 softplus 参数化的正对角矩阵。三次函数秩 2，wingrock 秩 4。这里没有把已有低秩核换成输入空间的 RBF；RBF 是公式 (7) 中的 **SVGD 粒子核 K**。
- 默认任务目标为附件公式的后验期望 NLL：L_hat = -E[log p(y|X,theta,w) | D,w]/m。
  使用同一任务数据的权重后验，并将任务得分设为 -m*L_hat；这是对论文 log Z 的替换。
  设置 parameters.task_objective="marginal_likelihood" 可运行论文的 GP 边缘似然目标。
- 保留 lambda=n、beta=m 对应的 1/(m+1) 聚合系数。小批量只抽完整任务，任务和乘 n/B。
- SVGD 含 RBF 吸引项和源粒子梯度排斥项，median bandwidth 每步更新。方向除以粒子数（等价于步长重标定），采用 Adam 预条件更新。
- 从超先验独立采样 **全部** 均值网络、特征网络及 P0 原始参数，不加载预训练网络，不冻结均值参数，不进行旧方法的两阶段训练。
- 超先验均值为 0，标准差沿用各自当前配置：wingrock 为 softplus(-1.5)=0.2014，三次函数为 softplus(0)=0.6931。观测噪声固定为已有数据的 0.01 / 0.1。归一化统计量只取训练数据。
- 小矩阵 A=I+F^T F/sigma²，F=Phi sqrt(P0)。边缘似然和后验均只分解 r×r 矩阵；复杂度 O(m r²+r³)，没有 m×m 核矩阵。小矩阵推断使用 float64，网络使用 float32。
- 训练日志按目标记录归一化单位的逐点 NLL。预测与测试指标恢复物理单位。

## 实验设置

| 实验 | 训练任务×点数 | 测试任务×点数 | 识别段 | 步数 |
|---|---|---|---|---|
| cubic | 100×100 | 10×30 | 排序后前 10 点 | 5000 |
| wingrock | 500×750 | 50×250 | t 属于 [0,1) 秒 | 5000 |

三次函数沿用 `y=2+a1*x+a2*x^3`，ai 独立 N(0,1)，x 独立 N(0,1)。wingrock 沿用随机激励、dt=0.02、std_a=0.5、训练15秒/测试5秒。两者 seed=444，任务 batch=64，Adam 步长 0.001。当前三次函数默认 5 个粒子，WingRock 配置为 10 个粒子。新方法的这些 SVGD 参数可通过 JSON 改动。

WingRock 的粒子数与训练 minibatch 显式配置在
`experiments/prior_epistemic/configs/pacoh_wingrock.json` 的 `parameters.n_particles`
和 `parameters.batch_size`。`methods/pacoh_svgd/adapter.py::train` 每步随机选择
64 条完整轨迹，每条保留全部 750 个点；`model.py::log_target` 用 n/B 修正任务和。
`eval_batch_size` 只控制评估分批，不影响训练 minibatch。
10 粒子实验编号为 `pacoh10_20261106`；下文 `pacoh01` 为此前 5 粒子的历史结果。

训练结束不等于已验证收敛。本轮仅一个种子，不据此声称优于已有方法或已验证 PAC 泛化界。训练集归一化属于数据依赖的参数化处理，严格理论界需另行处理，当前没有计算界值。

## 运行与查看

工作目录设为 paper_code，使用环境 `D:/anaconda/envs/py311/python.exe`。沿用原有 `run.py`：

```powershell
python run.py --experiment prior_epistemic --method pacoh_svgd --config pacoh_cubic --action all --run-id my_cubic
python run.py --experiment prior_epistemic --method pacoh_svgd --config pacoh_cubic --action epistemic --run-id my_cubic
python run.py --experiment prior_epistemic --method pacoh_svgd --config pacoh_cubic --action plot --run-id my_cubic
```

wingrock 将 config 改为 pacoh_wingrock，run-id 改为 my_wingrock。原有 `--dataset` 支持复用相同数据。不要用 all 覆盖已有 run-id。此次实际输出在 `outputs/prior_epistemic/{cubic,wingrock}/pacoh_svgd/pacoh01/`。

- `log.pkl`：PyTorch checkpoint（不是普通 pickle），包含完整参数、配置及训练历史。
- `dataset.pkl`：训练和测试数据。
- `training_metrics.json`：GPU 同步后的训练用时、含准备及保存的总训练用时、超先验和损失系数。
- `predict_metrics.json`：仅未参加识别的数据点的 RMSE、真正粒子高斯混合 NLPD、预测用时。
- `epistemic_metrics.json`：不使用识别数据的先验预测指标与用时。
- `predict.pkl` / `epistemic.pkl`：物理单位的逐粒子均值、逐粒子方差、粒子间均值方差、平均任务内 GP 方差、总 latent 方差和含噪观测方差。
- `figures/`：训练曲线、识别预测、先验预测、先验均值与方差函数的粒子对比。
- `run_*.json`：原有统一入口的完整配置和运行状态，新增各阶段墙钟计时。

全方差 `latent_var=between_prior_var+within_gp_var`。未识别时，within_gp_var 表示任务之间的函数变化；不要将其全部解释为对先验的认知不确定性。粒子间的先验均值/方差函数差异才体现超后验不确定性。识别后 within_gp_var 是任务函数的条件不确定性。图中的 ±1.96 标准差是矩带，不是高斯混合精确 95% 分位区间。

## 数学检查

```powershell
python -m methods.pacoh_svgd.verify
```

对照稠密 MultivariateNormal 的 log likelihood 及特征/均值梯度；检查 RBF 排斥方向、目标梯度有限、预测全方差关系。测试中使用的稠密协方差仅用于核验，不进入训练。

## 本轮实测结果（pacoh01）

硬件 NVIDIA GeForce RTX 5070，PyTorch 2.8.0+cu129。两组均完成 5000 步；`results.json` 汇总原始数字。

| 数据 | 训练秒数 | 识别后评估秒数 | 识别后 RMSE | 无识别先验 RMSE |
|---|---:|---:|---:|---:|
| cubic | 43.956 | 0.059 | 0.79533 | 80.68165 |
| wingrock | 150.054 | 0.126 | 0.03313 | 0.91672 |

评估用时包括 checkpoint/数据加载和指标计算；训练用时不含数据生成和绘图。先验 RMSE 是直接对随机任务函数评分，不能与识别后 RMSE 等价解释。

**三次函数先验表现不理想。** 识别后 GP 条件化可以补偿部分均值误差，但不能据此认为超后验已学好。沿用的 softplus(0) 超先验在四层 MLP 中产生较大初始函数输出，当前损失仍在下降；这只是可能的原因，本轮没有通过对照实验确认，也没有额外调参掩盖原始结果。先验粒子图和原始 checkpoint 均保留，便于下一步检查超先验尺度、训练步数与先验可辨识性。

最终核验同时比较了低秩预测与稠密条件高斯的逐粒子均值和方差，全部通过。

## 低秩任务损失

`model.low_rank_log_prob` 是薄适配层，调用已有的
`common/gp_prior_learn/utils.py::loglik_mvn`，不再单独维护一套似然计算。
共享函数新增 `noise_diag` 接口：直接传入噪声方差向量，用 Woodbury 与矩阵行列式引理计算；
仅构造/分解 r×r 小矩阵，不构造 m×m 的噪声矩阵或逆矩阵。支持粒子×任务双 batch。
PACOH 将 P0 的平方根吸收到特征，传 C=None 表示单位阵，并设置 include_constant=True，
保留完整高斯密度的常数项。旧调用方式与默认的省略常数行为保持不变。

默认后验期望目标使用白化权重。记 G=F^T F/sigma²、S=I+G、
a=S^-1 F^T(y-mu)/sigma²，则权重后验为 N(a,S^-1)，其平均负对数似然为

    L_hat = 0.5 * (log(2*pi*sigma²) + ||y-mu-Fa||²/(m*sigma²) + tr(S^-1 G)/m)

训练和条件预测共享小矩阵后验计算。训练对后验均值和协方差完整求导。
原边缘似然实验和未记录 task_objective 的旧 checkpoint 按原目标解释。

## 递推识别（函数式基础层）

共享基础函数位于 `common/gp_prior_learn/prior_learn.py`：`recursive_parameter_update`。
它由原 separated 模块抽出，只处理一组参数，显式传入上一时刻均值/协方差并返回新值。
原 methods 下的 GP 目录已删除，历史存档路径由 `common/serialization.py` 兼容；
原新增 RecursiveGaussianEstimator 类已删除，不再作为接口使用。

```python
from common.gp_prior_learn.prior_learn import recursive_parameter_update

mean, cov = recursive_parameter_update(phi_new, y_new-mu_new, mean, cov, noise_var)
```

PACOH 的 `methods/pacoh_svgd/recursive.py` 只负责归一化、粒子/任务状态和混合预测：

```python
online = model.new_recursive_estimator(batch_size=1)
online.update(x_new, y_new)       # 单任务 x:(N,dx)、y:(N,1)，物理单位，只传新增观测。
result = online.predict(x_query)
online.reset()                   # 恢复新任务先验，保留创建时的模型快照。
```

基础函数支持非对角正定先验，不保存历史数据，没有遗忘因子或过程噪声。
逐粒子预测保持等权；白化模型 F=Phi L 对应 z~N(0,I)，原权重 theta=Lz。
批量/递推预测共用 `_prediction_result`，噪声仅加到 observation_var。
验证已覆盖逐点/分块递推、状态重置、原始非对角核与白化预测的一致性。

## 格式约定

项目运行 Python 代码采用 Black 风格：4 空格缩进、统一运算符/逗号空格，目标行宽 100。
配置保存在根目录 `pyproject.toml`。格式整理覆盖 run.py、common、methods、models、
experiments、scripts（共享 GP 位于 common/gp_prior_learn）；reference_sources 是带哈希校验的原始快照，保持原样。
虚拟环境、依赖工具和 outputs 不参与格式整理。中文公式与维度注释保留。

## WingRock 粒子诊断

plot 读取已有模型及 predict.pkl/epistemic.pkl，调用 plotting.py，在当前 figures
目录生成五张 300 dpi 图片，不重训、不改动原预测结果，不画参数平均网络输出。

1. `01_particle_functions.png`：沿测试轨迹逐粒子展示 m(x) 与原始 phi(x)。
   phi 在归一化输入上求值；输出反归一化的尺度吸收到 P_phys=s_y² P。
   这里的 phi 不是 LowRankPrior.forward 返回的 F=phi chol(P)。
   不同粒子的基函数有旋转、排列和符号的不唯一性，应以核作为可比较对象。
2. `02_average_prior_vs_nominal.png`：直接平均 m_j 和 phi_j P_j phi_j^T，
   比较标称均值、数据生成过程的理论核；含对角方差及整条轨迹协方差热图。
   理论核复用原 cal_cov_theory 的两组参数乘子模型；它不等于固定标称参数的零方差。
3. `03_epistemic_state_plane.png`：theta∈[-4,4]、p∈[-10,10] 的 101×101 网格。
   分别画 Std_j[m_j(x)]、Std_j[k_j(x,x)]（超后验对均值与核对角的分歧），
   sqrt(E_j[k_j(x,x)])（任务内 GP 尺度）及总隐函数标准差。
   前两项量纲不同，不相加；核对角分歧并不描述全部非对角核的不确定性。
   白色线为有训练样本的网格单元边界，红线为选中的测试轨迹。
   网格每批512点，只算点方差，不构造完整网格协方差矩阵。
4. `04_mixture_prediction.png`：逐粒子条件化后再等权混合，对比使用识别段前后。
   混合分布为 sum_j Normal(mu_j,v_j)/K；均值为 mean_j(mu_j)，
   方差为 mean_j(v_j)+Var_j(mu_j)。预测观测时再加观测噪声方差。
   当前算法在新任务中保持粒子权重1/K，不按新任务的边缘似然重加权。
   图中区间通过高斯混合CDF求2.5%与97.5%分位数，不是正态矩匹配或同时置信带。

5. `05_theory_vs_mixture_moments.png`：在同一坐标中比较理论与混合均值，用半透明阴影表示各自均值 ±1 标准差。
   混合总方差为 mean_j(k_j(x,x))+Var_j(m_j(x))，不含观测噪声；
   与图2仅比较平均核的定义不同。使用原实验模型，未换成诊断续训模型。

`analysis_metrics.json` 保存标称对比和条件预测指标；`particle_analysis_data.npz`
保存逐粒子的m、phi、P、F、平均核与二维网格结果；`plot_metadata.json`列出当前图片。
原training.png保留；本次被替换的图放在实验目录的previous_plot_style中。
只完成部分评估时沿用原有可用结果绘图逻辑，三次函数绘图方式不变。

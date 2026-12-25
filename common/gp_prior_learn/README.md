# 共享 GP 学习模块

本目录只保存分离学习、全贝叶斯学习与 PACOH 共用的 GP 基础代码。
不依赖 methods 中的实验封装；methods 负责配置、训练循环、数据与结果管理。

- `kernel.py`：基础 RBF 核与核接口。
- `ker_net.py`：共享 MLP 特征核、低秩核与 Transformer 核。
- `utils.py`：MLP、正定/对角参数化、低秩边缘似然等公共计算。
- `prior_learn.py`：单组参数递推函数，不包含任何方法专用学习类。

分离方法的学习类位于 `methods/separated/prior_learn.py`；
全贝叶斯学习类位于 `methods/full_bayesian/bayesian_prior_learn.py`。
两者直接调用本目录中的核和计算工具；PACOH 的逐粒子逻辑留在其方法目录。

## 保留不同方法的原有默认设置

`BfnKer` 默认 Tanh + 完整正定 P0，供分离方法使用；
`BayesianBfnKer` 通过同一 BfnKer 实现选择 GELU + 对角 P0，供原全贝叶斯与 PACOH 使用。
不要将两者的默认设置混为一谈。协方差参数化、参数布局与原有 checkpoint 保持兼容。
通用 BfnKer 可显式选择 covariance="full" / "diagonal" 及 activation。

共享实现统一位于 `common/gp_prior_learn`。原顶层目录和两个 methods 下的旧目录已删除。
代码统一从 `common.gp_prior_learn` 导入；外部脚本也需更新导入路径。
历史 pickle 的类路径由 `common/serialization.py` 转换，不再依靠旧目录转发。

## 单组参数递推：函数而非类

```python
from common.gp_prior_learn.prior_learn import recursive_parameter_update

# 首次 theta_mean=zeros(r,1)，theta_cov=P0；之后传回上一次返回值。
# phi_new:(N,r)，residual_new=y_new-mu_new:(N,1)，noise_var 为标量方差。
theta_mean, theta_cov = recursive_parameter_update(
    phi_new, residual_new, theta_mean, theta_cov, noise_var
)
```

函数只更新一组参数，不包含粒子/任务批维度，不保存状态，不修改输入。
支持单点和数据块、非对角正定先验；双精度计算，只分解 r×r 矩阵。
每次只传新增观测；网络与噪声应固定，没有遗忘因子或过程噪声。
原分离模型提供与批量 identify_parameters 对应的方法：

```python
# model 是分离方法的 ExactPL，首次不传状态。
mean, cov = model.identify_parameters_recursive(x_first, y_first)
mean, cov = model.identify_parameters_recursive(x_next, y_next, mean, cov)
```

x:(N,dx)，y:(N,1)。该方法复用 self.mean、self.ker.phi、self.ker.P0、self.stdM。
PACOH 的逐粒子/逐任务状态保存在 `methods/pacoh_svgd/recursive.py`，
每次更新调用同一个 recursive_parameter_update；F=Phi L 时估计白化权重 z，先验为 N(0,I)。

## 核验

`python -m methods.pacoh_svgd.verify` 包含低秩似然、非对角核、递推/批量一致性检查。
迁移还核对了两种原方法的相同参数预测逐值不变、旧模型加载与新旧 pickle 路径兼容。
原始 reference_sources 哈希保持不变，未重新训练或覆盖已有实验结果。

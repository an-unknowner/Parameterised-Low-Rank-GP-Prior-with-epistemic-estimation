# Low-rank GP prior learning — 论文配套实验代码

整理日期：2026-11-03。来源为 `wingrock分离全预测` 与 `wingrock全贝叶斯全预测`。
参考本地论文 `../../论文/正文/正文v1/main.tex` 的附录 A、B 及 Experiments 提纲。
这是保留当前算法行为的模块化整理；论文与实现尚未完全一致，详见 `docs/paper_mapping.md`。
原项目未修改。本目录独立运行，不依赖原目录的代码或数据。

## 当前训练与在线辨识入口

- WingRock 六参数实验按顺序运行 experiments/wingrock_comparison 下的 six_train.py、six_base.py、six_eval.py、six_report.py。变秩实验另用 six_rank_train.py 和 six_eval.py --rank 6（或 8、12）。
- 四旋翼从 experiments.quadrotor.run 训练，使用 experiments.quadrotor.online 递推，online_em 读取已有预测以评估粒子权重。
- 三次函数实验使用 experiments.cubic_online、experiments.cubic_transfer 和 experiments.cubic_pacoh40_em。
- 保留的历史实验模块提供上述入口依赖的训练、数据和预测函数。下方统一入口用于原始注册实验。

## 目录

```text
paper_code/
  common/                         公共运行器、接口契约、配置、旧存档加载
    gp_prior_learn/                共享 GP 核、低秩计算和单组参数递推
  models/
    registry.py                   动力学模型注册表
    wingrock/                     公共 WingRock 模型和数据入口
    template/                     新模型数据接口
  methods/
    separated/                    分离训练算法、网络、预测及绘图实现
    full_bayesian/                全贝叶斯算法、网络、预测及绘图实现
    pacoh_svgd/                    PACOH 粒子学习、逐粒子递推和预测
  experiments/
    prior_learning/               实验一：单独先验学习
      configs/                    WingRock 默认配置和微型验证配置
      methods/separated/          本实验的方法入口
      experiment.json             本实验的方法注册表
      run.py
    prior_epistemic/              实验二：先验认知不确定性学习
      configs/
      methods/full_bayesian/
      experiment.json
      run.py
  reference_sources/              原始 Python 快照、数据与训练存档
    separated/data/               分离方法原始数据集和模型
    full_bayesian/data/            全贝叶斯原始数据集、预训练和训练模型
  outputs/                        按实验/模型/方法/运行编号隔离的结果
  docs/                           论文对应、扩展约定、验证记录、来源校验清单
  scripts/verify_sources.py        检查原代码及本地快照 SHA-256
  run.py                          统一入口
  requirements.txt
```

## 环境和运行

Python 3.11；安装 `python -m pip install -r requirements.txt`。PyTorch 按运行机器配置 CPU/CUDA 环境。
本机已验证环境为 `D:/anaconda/envs/py311/python.exe`；具体依赖版本见 `docs/environment.json`。
以下命令在 paper_code 下执行，也可使用实验 run.py 的绝对路径从任意位置运行。

```powershell
python run.py --experiment prior_learning --action config
python run.py --experiment prior_learning --action all --config smoke --run-id smoke01
python run.py --experiment prior_epistemic --action all --config smoke --run-id smoke01
python run.py --experiment prior_epistemic --action epistemic --config smoke --run-id smoke01
python run.py --experiment prior_epistemic --action plot --config smoke --run-id smoke01
```

`smoke` 只验证流程，3 条训练轨迹、5 条测试轨迹、每条 10 点、1 轮更新，不是论文结果。
正式运行将 `--config smoke` 替换为 `--config wingrock`；后者保留原代码默认训练规模。
默认 action 为 config，只显示参数。all 执行 data、train、predict；plot 和 epistemic 单独执行。
默认无图形窗口，图片保存为 PNG。已有数据/训练文件禁止覆盖，重复实验用新的 run-id。
每次操作保存 JSON，记录实际参数、随机种子、环境、动作、状态和错误；checkpoint 与数据路径均可显式指定。
预测输出保留原方法的字典格式及原物理单位，尚未强行合并不同方法的统计量定义。

## 使用原存档

```powershell
python run.py --experiment prior_learning --action predict --dataset reference_sources/separated/data/dataset.pkl --checkpoint reference_sources/separated/data/log.pkl --run-id reference
python run.py --experiment prior_epistemic --action predict --dataset reference_sources/full_bayesian/data/dataset.pkl --checkpoint reference_sources/full_bayesian/data/log.pkl --run-id reference
```

公共加载器重映射旧模块路径，先将 torch 存储加载到 CPU，再由方法接口转到配置设备。
只读取本项目可信 pkl；不要加载陌生来源的 pickle。原存档不是本次整理后重训练的论文结果。
专用二维分析脚本的原样快照保存在 reference_sources，包含原路径假设；它们不属于新的统一运行入口。
需要对应分析时优先调用方法 Predict 的 grid_epistemic_gmm / traj_epistemic_gmm 等接口，并将图片写入 cfg.pics_path。

## 后续扩展

见 `docs/extension_guide.md`。新增实验、模型、方法各有独立入口。
历史规模/覆盖度扫描和统一误差、覆盖率、计时汇总尚未实现，论文实验章节当前也仍是提纲。

## WingedCone 的 PriorGP 随机参考闭环

在 paper_code 根目录，用安装了项目依赖的 Python 运行。

```powershell
python -m experiments.wingedcone_control.priorgp_random --seconds 100 --reference-seed 2026 --plant-seed 707
```

默认加载 500 个历史任务实验保存的三个单先验检查点。在每个控制步，现有反步控制器给出目标角加速度，`cal_fM_gM` 在当前状态及候选舵角处对标称动力学与 PriorGP 残差之和求局部仿射近似，再由现有阻尼逆求舵角。模拟器推进后，新增角加速度观测用于递推更新 PriorGP 系数。

参考信号为随机频率和相位的平滑多正弦姿态指令。滚转、俯仰、偏航各由四个正弦分量组成，幅值之和分别为 50°、4°、5°。两类随机种子分别控制参考信号和仿真对象的参数扰动。输出位于 `outputs/wingedcone_control/priorgp_random_amp50_4_5_ref2026_plant707_100s`，包含时序、跟踪图、实验配置和误差汇总。各轴 RMSE 与参考标准差之比用于对照该轴的指令波动幅度。

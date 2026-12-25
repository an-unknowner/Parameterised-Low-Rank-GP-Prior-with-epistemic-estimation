# 定常风加速度实验：当前状态和四帧 PWM

仅初始化时将采样协方差加 0.5I 后反编码，训练、预测及递推均无固定偏移。两种方法仅保留高斯初始化，不优化超先验罚项。均值和特征网络各用四层 40、50、40、30 单元 GELU。PACOH 采用 10 粒子等权混合，不做 EM。训练后用 python -m experiments.quadrotor.online 运行先预测后更新的递推评估。

在 paper_code 根目录运行 `python -m experiments.quadrotor.run --steps 200`。省略 steps 时按 WingedCone 默认值训练 2000 步。相同步数会覆盖该次结果。

数据源：TengjieZheng/flight-dynamics-learning-benchmark，脚本版本 3cd0aecaccf2e1e5593ac5720b09b03bfb43c960。将该仓库克隆至本目录 benchmark，保留 datasets/quadrotor/multi_wind_261209/scripts。将发布版本 quadrotor-261209-v1.0.0 的 raw.zip 中 rand_step_state0.csv 至 rand_step_state7.csv 平铺至 data/。原包 SHA256：c2ed6563ad8bb0679352550bde4547acfd15a227e7d325d0829c214f0d5200cb。

仅用完整有效的 trajectory 行。官方 20 Hz 线性插值、姿态 SLERP、PWM 零阶保持。输入为当前帧位置、速度、旋转矩阵前两列逐行展开、当前三轴角速度和四路 PWM，再依次追加过去 1、2、3 帧的四路 PWM，共 31 维。每个连续段和划分独立构窗，不补零。输出为同帧 acceleration_world，保留重力基线。新结果目录为 outputs/rates_pwm3_gap5_mlp40x50x40x30_init05I_nohyper_p10_rank{rank}_steps*，两个评估入口读取其中 2000 步的模型，不使用旧 16 维检查点。

0–6 各自按时间 60/20/20 划分，两个边界各自前后各 5 秒不用，先切分再分别重采样（所有段都用 tv_test 跳过官方二次划分）。为复用批训练，训练和验证监控分别均匀抽至最短任务长度。仅训练数据决定归一化和各轴噪声（训练标准差的 8%，假设值）。验证只监控，不选择检查点。7 使用官方整段保留分支（内部标签 tv_test 只表示不切分），文件仍为固定档位 7，不读取时变 CSV。

复用 wingedcone_control.run 的单先验边缘似然和 10 粒子 SVGD，rank 由环境变量 QUAD_RANK 指定（4、6、8、10，默认 4），训练和两个评估入口需使用相同设置，每轴独立。固定步数后零样本评估，不使用任何上下文标签更新后验。metrics.csv 为各完整评估段的 RMSE、MAE（m/s²）；mean_rmse.csv 对各档位 RMSE 等权平均。模型与验证历史在对应 outputs/rates_pwm3_gap5_mlp40x50x40x30_init05I_nohyper_p10_rank{rank}_steps*/models 下。

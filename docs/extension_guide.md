# 公共接口与扩展

## 新方法

1. 在目标实验的 methods 下新建方法包及 method.py。
2. 实现 build_config()、train(cfg)、predict(cfg)、plot(cfg)。build_config 返回 argparse.Namespace。
3. 在该实验 experiment.json 的 methods 中加入 `"名称": "experiments.实验.methods.名称.method"`，然后 `--method 名称`。
4. 可复用的方法实现放根目录 methods/名称，实验子目录只放实验适配入口。不要把新算法加到公共 runner 的条件分支里。

train 读取 cfg.dataset_path，保存 cfg.log_path；predict 读取两者并返回字典；plot 使用 cfg.pics_path。可选 epistemic(cfg) 返回专属认知分析字典。接口定义见 common/interfaces.py。
数据生成时未识别的方法名称采用分离方法的数据生成器；实验比较推荐先生成一份数据，再用 --dataset 共同读取，避免不同方法各自采样。

## 新模型

复制 models/template，实现 generate(cfg,method)，在 models/registry.py 注册模块路径，并新建实验 configs/模型.json。
数据保存为 train/test 字典：x [轨迹数,时间点,dx]，y/yn [轨迹数,时间点,dy]，yn 为含噪观测；不要用测试数据计算归一化。
现有轨迹预测还需要 t；WingRock 专属不确定性图依赖 sys、Delta、Phi、a 等原字段。新系统需提供对应评价适配，不能只替换名字直接复用物理解释。
现有两种辨识算法目前限制 dy=1、核含 phi 与 P0；扩展多输出时须单独修改算法并验证。
原 --model=exact 是 GP 推断类型，JSON 的 dynamics 才是动力学模型选择，两者不混用。

## 新实验和复现

复制一个 experiments 子目录，修改 run.py 的 experiment、experiment.json 和配置。该实验独立 run.py 可直接运行；使用根 run.py 时将名称加入 choices。
配置 parameters 覆盖已有方法参数（未知键报错），evaluation 设置轨迹编号、辨识起止时间、MC 样本数。JSON 布尔值使用 true/false。
数据先生成，之后可以更换训练配置而显式复用同一 --dataset；保存的 run_*.json 才是每次真实使用的配置。
比较需统一数据、划分、种子列表、MC 数、运行设备和预算，并独立报告预测误差、覆盖率及更新耗时。
outputs 中的日志模型保留原 pickle 保存方式；跨版本长期交换建议后续另行设计 state_dict 与纯数组格式，本次不更改存档语义。

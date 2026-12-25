"""实验入口：选择方法、配置和步骤；具体实验参数在 JSON 文件中设置。"""

import sys
from pathlib import Path

# 支持从 IDE 或任意工作目录启动。
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.runner import main, run_from_settings

# 本入口固定运行 prior_epistemic（先验认知不确定性实验）。
# METHOD 可用设置：
#   "pacoh_svgd"   ：从超先验采样粒子，用 SVGD 学习低秩 GP 先验的超后验。
#   "full_bayesian"：原全贝叶斯方法，先预训练，再学习网络参数分布。
METHOD = "pacoh_svgd"

# CONFIG 可用设置（填写文件名，不带 .json）：
#   "pacoh_wingrock"：PACOH 的 wingrock 实验，配合 pacoh_svgd。
#   "pacoh_cubic"   ：PACOH 的三次函数实验，配合 pacoh_svgd。
#   "wingrock"      ：原全贝叶斯方法的完整 wingrock 实验，配合 full_bayesian。
#   "smoke"         ：原全贝叶斯方法的小规模流程检查，配合 full_bayesian。
CONFIG = "pacoh_wingrock"

# 实验参数文件就在本文件旁的 configs 目录：
#   configs/pacoh_wingrock.json：PACOH wingrock 参数。
#   configs/pacoh_cubic.json   ：PACOH 三次函数参数。
#   configs/wingrock.json      ：原全贝叶斯方法的完整实验参数。
#   configs/smoke.json         ：原全贝叶斯方法的快速检查参数。
# 在 JSON 的 parameters 中修改数据/训练参数，在 evaluation 中修改评估参数。
# JSON 只覆盖指定项；未写出的参数沿用方法默认值。默认值定义位置
# （相对于 paper_code）：
#   methods/full_bayesian/main.py 的 build_args()：原全贝叶斯默认参数。
#   methods/pacoh_svgd/adapter.py 的 build_config()：PACOH 在上述默认值上扩展。

# ACTIONS：按列表顺序执行；可用设置及含义如下。
#   "config" ：只打印最终配置，不生成数据、不训练；必须单独使用。
#   "data"   ：按所选配置生成训练集和测试集，保存 dataset.pkl。
#   "train"  ：读取已有 dataset.pkl，从头训练并保存模型；不是断点续训。
#   "predict"：读取已有数据和模型，用识别段数据进行条件预测并保存结果。
#   "epistemic"：评估并保存先验认知不确定性；支持 pacoh_svgd / full_bayesian。
#   "plot"   ：生成并保存结果图片；不会打开图片窗口。
#              PACOH 从已保存的 predict/epistemic 结果绘图，先执行对应步骤。
#   "all"    ：依次执行 data → train → predict，不包含绘图。
# all 已包含的步骤不要再重复列出；某一步失败后，后续步骤不再执行。
# 完整不确定性实验：["all", "epistemic", "plot"]。
# 已有模型重新评估：["predict", "epistemic", "plot"]；只重新出图：["plot"]。
ACTIONS = ["config"]

# RUN_ID：自定义实验编号，可用英文字母、数字、下划线和短横线。
# 结果保存到 paper_code/outputs/<实验类别>/<数据类型>/<方法>/<RUN_ID>/。
# 新训练使用新编号，避免覆盖已有数据/模型；评估或绘图使用已有实验编号。
RUN_ID = "manual01"

if __name__ == "__main__":
    if len(sys.argv) > 1:
        # 带命令行参数时采用 CLI + JSON，忽略本文件上方设置。
        # 命令行支持 --method / --config / --action / --run-id；--help 查看全部选项。
        main(experiment="prior_epistemic")
    else:
        # 点击运行或不带命令行参数时，使用上方设置；具体参数全部读取配置文件。
        run_from_settings(
            experiment="prior_epistemic",
            method=METHOD,
            config=CONFIG,
            actions=ACTIONS,
            run_id=RUN_ID,
        )

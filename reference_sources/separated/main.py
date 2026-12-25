import os
import sys
import matplotlib

# Matplotlib 后端只在程序入口统一设置，并且必须早于 pyplot 导入。
# 桌面环境使用 TkAgg；无显示服务的 Linux 容器使用 Agg 保存图片。
has_display = (
    sys.platform in {"win32", "darwin"}
    or bool(os.environ.get("DISPLAY"))
    or bool(os.environ.get("WAYLAND_DISPLAY"))
)
matplotlib.use("TkAgg" if has_display else "Agg")

import argparse

import numpy as np
import torch
from torch import Tensor
from matplotlib import pyplot as plt

import utils, data, res
from learner import Train, Predict

def build_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    # 基本设置
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=444)
    parser.add_argument("--dataset_path", type=str, default="./data/dataset.pkl")
    parser.add_argument("--log_path", type=str, default="./data/log.pkl")
    parser.add_argument("--pics_path", type=str, default="./res/")

    # WingRock 仿真参数
    dt = 0.02
    parser.add_argument("--dt", type=float, default=dt)
    parser.add_argument("--tau", type=float, default=0.30)

    # 训练激励：正弦控制指令 delta = A sin(2*pi*f*t + phase) + bias / 随机控制指令 amp幅度以内，限制变化量为max_step
    parser.add_argument("--dataset", type=str, default="rand", choices=["sin", "rand"])
    parser.add_argument("--train_time", type=float, default=15.0)
    parser.add_argument("--train_amp", type=float, default=5.0)
    parser.add_argument("--train_freq", type=float, default=0.50)
    parser.add_argument("--train_phase", type=float, default=0.0)
    parser.add_argument("--train_bias", type=float, default=0.0)
    parser.add_argument("--max_step", type=float, default=dt*5)
    parser.add_argument("--n_train_traj", type=int, default=500)
    parser.add_argument("--std_a", type=float, default=0.5)

    # 测试激励：略改相位/幅值，检查泛化
    parser.add_argument("--test_time", type=float, default=5.0)
    parser.add_argument("--test_amp", type=float, default=3.0)
    parser.add_argument("--test_freq", type=float, default=0.40)
    parser.add_argument("--test_phase", type=float, default=np.pi / 4)
    parser.add_argument("--test_bias", type=float, default=0.0)
    parser.add_argument("--n_test_traj", type=int, default=50)

    # PriorLearn 参数
    parser.add_argument("--model", type=str, default="exact")
    parser.add_argument("--ker_net", type=str, default="bfn", choices=["mlp_rbf", "tf", "bfn"])
    parser.add_argument("--dx", type=int, default=2)
    parser.add_argument("--dy", type=int, default=1)
    parser.add_argument("--dz", type=int, default=4)
    parser.add_argument('--stdM', type=Tensor, default=torch.tensor([1e-2]))
    parser.add_argument('--jitter', type=float, default=1e-10)

    # 优化参数
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--scheduler", type=str, default="1cycle", choices=["exp", "cos", "1cycle", "plateau"])
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--print_every", type=int, default=100)
    parser.add_argument('--wd', type=float, default=0e-8, help='weight decay')
    parser.add_argument('--grad_max', type=float, default=1e-4, help='gradient max')
    parser.add_argument('--n_iters', type=int, default=5000, help='number of max iterations')
    parser.add_argument('--isSchdStep', type=bool, default=True, help='is scheduler step')
    parser.add_argument('--n_pretrain', type=int, default=3000, help='number of mean pretraining steps')
    parser.add_argument('--n_mean', type=int, default=5, help='number of mean steps')
    parser.add_argument('--n_cov', type=int, default=3, help='number of cov steps')

    return parser.parse_args()

def pre_training(cfg: argparse.Namespace):
    trainer = Train(cfg)
    trainer.run()
    res.result_plot(cfg)
    return trainer

def dataset_generate(cfg: argparse.Namespace):
    data_generator = data.Data_Gen(cfg)
    data_generator.run()
    data_generator.data_show()
    return data_generator

def traj_predict(cfg: argparse.Namespace):
    predictor = Predict(cfg)
    log_pre = predictor.traj_identify_predict_after_t0(4, t1=0, t2=4.5, data="test", flag_compare=False)
    predictor.plot_traj_identify_single(log_pre)
    return log_pre


if __name__ == "__main__":

    cfg = build_args()
    utils.set_seed(cfg.seed)

    # data_generator = dataset_generate(cfg)
    # trainer = pre_training(cfg)

    log = utils.load_pickle(cfg.log_path)
    res.result_plot(cfg)
    traj_predict(cfg)

    plt.show()
    print("Done...for now")

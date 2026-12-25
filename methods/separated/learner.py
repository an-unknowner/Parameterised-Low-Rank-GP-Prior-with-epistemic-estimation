import numpy as np
import torch
from tqdm import tqdm

from methods.separated import utils, res
from .prior_learn import PriorLearn
from methods.separated.utils import Np2Tensor


class Train(utils.ITrainAttrLog):
    def __init__(self, args):
        super().__init__(logpath=args.log_path)
        self.args = args

        dataset = utils.load_pickle(args.dataset_path)
        self.data = dataset
        self.data_train, self.data_test = dataset["train"], dataset["test"]

        # 统一转换为 tensor
        for key, value in self.data_train.items():
            self.data_train[key] = utils.Np2Tensor(x=self.data_train[key], device=args.device)
        for key, value in self.data_test.items():
            self.data_test[key] = utils.Np2Tensor(x=self.data_test[key], device=args.device)

        # 保证关键训练数据维度正确
        self.data_train["x"] = utils.ensure_3d(self.data_train["x"])
        self.data_train["y"] = utils.ensure_3d(self.data_train["y"])
        self.data_train["yn"] = utils.ensure_3d(self.data_train["yn"])

        self.data_test["x"] = utils.ensure_3d(self.data_test["x"])
        self.data_test["y"] = utils.ensure_3d(self.data_test["y"])
        self.data_test["yn"] = utils.ensure_3d(self.data_test["yn"])

        print("Train x shape:", tuple(self.data_train["x"].shape))
        print("Train yn shape:", tuple(self.data_train["yn"].shape))
        print("Test x shape:", tuple(self.data_test["x"].shape))
        print("Test yn shape:", tuple(self.data_test["yn"].shape))

        # 构造模型
        self.model = PriorLearn(args, x=self.data_train["x"], y=self.data_train["yn"]).to(
            args.device
        )

        self.optim_mean = torch.optim.Adam(
            self.model.mean.parameters(), lr=args.lr, weight_decay=args.wd
        )
        self.optim_ker = torch.optim.Adam(
            list(self.model.ker.parameters()) + list(self.model.stdM_param.parameters()),
            lr=args.lr,
            weight_decay=args.wd,
        )

        self.sched_mean = utils.get_scheduler(
            self.optim_mean, self.args.n_iters * self.args.n_mean, self.args.lr, type=args.scheduler
        )
        self.sched_ker = utils.get_scheduler(
            self.optim_ker, self.args.n_iters * self.args.n_cov, self.args.lr, type=args.scheduler
        )

        self.data_recorder = utils.DataRecorder()
        self.log_content = [
            "model",
            "optim_mean",
            "optim_ker",
            "losses",
            "data",
            "sched_mean",
            "sched_ker",
            "data_recorder",
        ]
        self.add_names_log(self.log_content)

    def data_record_update(self):
        data_name = []
        data_vec = []
        self.data_recorder.data_add(data_name, data_vec)

    def run(self):
        self.losses = []
        self.model.train()

        pbar = tqdm(
            range(len(self.losses), self.args.n_iters), total=self.args.n_iters - len(self.losses)
        )

        for i in pbar:

            for _ in range(self.args.n_mean):
                loss = self.optimize_step(self.optim_mean, self.sched_mean)
            for _ in range(self.args.n_cov):
                loss = self.optimize_step(self.optim_ker, self.sched_ker)

            self.losses.append(loss)

            self.param_update()
            pbar.set_postfix(
                loss=loss,
                # grad=grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm,
                stdM=self.stdM,
                ls=self.ls,
                var=self.var,
            )

            self.data_record_update()
            # self.update_log_best(loss.item())

        self.save_log(name=self.args.log_path)
        self.log = self.get_log()

        print("training log saved. path: {}".format(self.args.log_path))

    def param_update(self):
        self.stdM = utils.Torch2Np(self.model.stdM)
        self.ls = None
        self.var = None

    @torch.no_grad()
    def eval_test_loss(self):
        self.model.eval()
        test_loss = -self.model.loglik(self.data_test["x"], self.data_test["yn"]).mean()
        self.model.train()
        return test_loss.item()

    def optimize_step(self, optimizer, scheduler):
        optimizer.zero_grad()

        loss = self.model()
        loss.backward()

        optimizer.step()
        if self.args.isSchdStep:
            if self.args.scheduler == "plateau":
                scheduler.step(loss.item())
            else:
                scheduler.step()

        return loss.item()


class Predict:
    def __init__(self, args):
        self.args = args
        train_log = utils.load_pickle(args.log_path)
        self.dataset = utils.load_pickle(args.dataset_path)

        self.model = train_log["model"]
        self.ker = train_log["model"].ker

    def traj_identify(self, id, data="train", flag_compare=False):
        """对整条轨迹进行参数条件高斯预测
        取data中第id条轨迹 建模 y = m(x) + phi(x)θ + w
        其中w为测量噪声，利用联合分布 # [y] ~ N( [ m(x)]  [ φ P φ^T + Σ_n ⊗ I_n      φ P] )
                                  [θ]    ( [  0  ], [P φ^T                    P   ] )
        进行条件高斯分布预测，采用伍德伯里公式求逆减少计算量
        """

        # 读取数据
        data = self.dataset[data]
        device = self.args.device
        traj_x = Np2Tensor(data["x"][id], device=device)
        traj_y = Np2Tensor(data["y"][id], device=device)
        traj_yn = Np2Tensor(data["yn"][id], device=device)

        # 高斯过程参数批计算
        if not flag_compare:
            P = self.ker.P0.to(device)
        else:
            P = torch.eye(self.ker.P0.shape[-1], device=device, dtype=self.ker.P0.dtype) * 1000
        y_mean = self.model.mean(traj_x)
        phi = self.ker.phi(traj_x)
        n = traj_x.shape[-2]
        Sigma_noise = self.args.stdM * self.args.stdM * torch.eye(n)
        Sigma_noise = Sigma_noise.to(device)

        # 条件高斯预测
        Sigma21 = P @ phi.transpose(-1, -2)
        inv_Sigma11 = utils.woodbury_inverse_torch(Sigma_noise, phi, P)

        theta_m = Sigma21 @ inv_Sigma11 @ (traj_yn - y_mean)
        theta_cov = P - Sigma21 @ inv_Sigma11 @ Sigma21.transpose(-1, -2)

        # 预测实际轨迹
        y_pred = y_mean + phi @ theta_m
        y_cov = phi @ theta_cov @ phi.transpose(-1, -2)
        y_std = torch.sqrt(torch.diagonal(y_cov))

        # 记录预测结果
        self.log_pre = {
            "id": id,
            "flag_compare": flag_compare,
            "t": data["t"][id],
            "x": traj_x.detach().cpu().numpy(),
            "y": traj_y.detach()
            .cpu()
            .numpy()
            .reshape(
                -1,
            ),
            "yn": traj_yn.detach()
            .cpu()
            .numpy()
            .reshape(
                -1,
            ),
            "y_pre": y_pred.detach()
            .cpu()
            .numpy()
            .reshape(
                -1,
            ),
            "y_std": y_std.detach()
            .cpu()
            .numpy()
            .reshape(
                -1,
            ),
            "theta": theta_m.detach().cpu().numpy(),
            "theta_cov": theta_cov.detach().cpu().numpy(),
        }

        return self.log_pre

    def traj_identify_predict_after_t0(self, id, t1=0, t2=4, data="train", flag_compare=False):
        """
        用 t0 以前的数据辨识 theta，再预测 t0 之后的 y

        模型:
            y = m(x) + phi(x) theta + w

        其中
            theta ~ N(0, P)
            w ~ N(0, sigma^2 I)

        参数
        ----
        id : int
            第 id 条轨迹
        t0 : float
            分界时刻。用 t < t0 的数据辨识 theta，用 t >= t0 的数据预测
        data : str
            "train" / "test"

        返回
        ----
        log_pre : dict
        """

        data_dict = self.dataset[data]
        device = self.args.device

        # ===== 读取整条轨迹 =====
        t = np.asarray(data_dict["t"][id])
        traj_x = Np2Tensor(data_dict["x"][id], device=device)
        traj_y = Np2Tensor(data_dict["y"][id], device=device)
        traj_yn = Np2Tensor(data_dict["yn"][id], device=device)

        # ===== 按 t0 划分 =====
        idx_hist = np.where((t1 < t) & (t < t2))[0]
        idx_pred = np.where((t <= t1) | (t >= t2))[0]

        if len(idx_hist) == 0:
            raise ValueError("t0 过小，t < t0 的历史数据为空，无法辨识 theta")
        if len(idx_pred) == 0:
            raise ValueError("t0 过大，t >= t0 的预测区间为空")

        # 历史段：用于辨识 theta
        x_hist = traj_x[idx_hist]
        yn_hist = traj_yn[idx_hist]

        # 未来段：用于预测 y
        x_pred = traj_x[idx_pred]
        t_pred = t[idx_pred]

        # ===== 预训练参数 =====
        if not flag_compare:
            P = self.ker.P0.to(device)
        else:
            P = torch.eye(self.ker.P0.shape[-1], device=device, dtype=self.ker.P0.dtype)

        # 历史段特征
        mean_hist = self.model.mean(x_hist)  # (n_hist,) 或 (n_hist,1)
        phi_hist = self.ker.phi(x_hist)  # (n_hist, dphi)

        n_hist = x_hist.shape[-2]
        sigma2 = self.args.stdM * self.args.stdM
        Sigma_noise_hist = sigma2 * torch.eye(n_hist, dtype=phi_hist.dtype)
        Sigma_noise_hist = Sigma_noise_hist.to(device)

        # ===== 用历史数据做条件高斯推断 theta | y_hist =====
        # Sigma11 = phi_hist P phi_hist^T + sigma^2 I
        # Sigma21 = P phi_hist^T
        Sigma21 = P @ phi_hist.transpose(-1, -2)  # (dphi, n_hist)

        inv_Sigma11 = utils.woodbury_inverse_torch(
            Sigma_noise_hist, phi_hist, P
        )  # (n_hist, n_hist)

        resid_hist = yn_hist - mean_hist
        if resid_hist.ndim == 1:
            resid_hist = resid_hist.unsqueeze(-1)  # (n_hist,1)

        theta_m = Sigma21 @ inv_Sigma11 @ resid_hist

        # 使用伍德伯里公式逆运算整体计算协方差
        # P - P Φ^T (Φ P Φ^T + Σ_M^-1) Φ P = (P^-1 + Φ^T Σ_M^-1 Φ)^-1
        inv_Sigma_noise_hist = 1 / sigma2 * torch.eye(n_hist, dtype=phi_hist.dtype)
        inv_Sigma_noise_hist = inv_Sigma_noise_hist.to(device)
        inv_P = utils.inv_by_solve(P)

        theta_cov = utils.inv_by_solve(
            inv_P + phi_hist.transpose(-1, -2) @ inv_Sigma_noise_hist @ phi_hist
        )

        # 若输出想保持 1D
        theta_m_out = theta_m.squeeze(-1) if theta_m.shape[-1] == 1 else theta_m

        # ===== 用后验 theta 预测未来段 y =====
        mean_pred = self.model.mean(x_pred)  # (n_pred,) 或 (n_pred,1)
        phi_pred = self.ker.phi(x_pred)  # (n_pred, dphi)

        if mean_pred.ndim == 1:
            mean_pred = mean_pred.unsqueeze(-1)

        y_pred = mean_pred + phi_pred @ theta_m  # (n_pred,1)

        y_cov = phi_pred @ theta_cov @ phi_pred.transpose(-1, -2)
        y_std = torch.sqrt(torch.diagonal(y_cov))

        # ===== 记录结果 =====
        self.log_pre = {
            "id": id,
            "t1": t1,
            "t2": t2,
            "flag_compare": flag_compare,
            "t": t,
            "x": traj_x.detach().cpu().numpy(),
            "y": traj_y.detach()
            .cpu()
            .numpy()
            .reshape(
                -1,
            ),
            "yn": traj_yn.detach()
            .cpu()
            .numpy()
            .reshape(
                -1,
            ),
            "t_pred": t_pred,
            "x_pred": x_pred.detach().cpu().numpy(),
            "y_pre": y_pred.detach()
            .cpu()
            .numpy()
            .reshape(
                -1,
            ),
            "y_std": y_std.detach()
            .cpu()
            .numpy()
            .reshape(
                -1,
            ),
            "theta": theta_m_out.detach().cpu().numpy(),
            "theta_cov": theta_cov.detach().cpu().numpy(),
        }

        return self.log_pre

    def plot_traj_identify_single(self, log_pre):

        id = log_pre["id"]
        flag = log_pre["flag_compare"]

        sys = self.dataset["sys"]
        sys.reset_W()
        y_nominal = sys.uncertainty(log_pre["x_pred"])[0]
        log_pre["y_nominal"] = y_nominal.reshape(
            -1,
        )

        fig = res.plot_traj_identify(log_pre)
        tag = "_compare" if flag else ""
        fig.savefig(self.args.pics_path + f"traj_identify_{id}{tag}.png")
        return fig


if __name__ == "__main__":

    print("Done...for now")

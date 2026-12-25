"""读取可信本地存档；集中转换旧类路径，不依赖旧目录或全局模块别名。"""

import io
import pickle


class LegacyUnpickler(pickle.Unpickler):
    def __init__(self, stream, method):
        super().__init__(stream)
        self.method = method

    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            import torch

            return lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)

        # 存档可能记录原始顶层路径，或整理后的 methods.<方法>.gp_prior_learn 路径。
        # 显式路径优先于调用方 method；兼容此前临时放在 common 的学习类。
        gp_method = self.method
        gp_module = None
        for method in ("separated", "full_bayesian"):
            prefix = f"methods.{method}.gp_prior_learn."
            if module.startswith(prefix):
                gp_method = method
                gp_module = module[len(prefix) :]
                break
        if module.startswith("gp_prior_learn."):
            gp_module = module[len("gp_prior_learn.") :]
        # common 中的分离学习类也曾写入存档；共享递推函数仍留在原位置。
        if module == "common.gp_prior_learn.bayesian_prior_learn":
            gp_module = "bayesian_prior_learn"
        elif module == "common.gp_prior_learn.prior_learn" and name in (
            "BasePriorLearn",
            "ExactPL",
            "PriorLearn",
        ):
            gp_module = "prior_learn"
            gp_method = "separated"
        if gp_module is not None:
            # 原来同名的 prior_learn 实际包含两种不同学习策略，不能混用。
            if gp_module == "prior_learn" and gp_method == "full_bayesian":
                gp_module = "bayesian_prior_learn"
            if gp_module == "ker_net" and name == "BfnKer" and gp_method == "full_bayesian":
                name = "BayesianBfnKer"
            if gp_module == "bayesian_prior_learn":
                module = "methods.full_bayesian.bayesian_prior_learn"
            elif gp_module == "prior_learn" and name in ("BasePriorLearn", "ExactPL", "PriorLearn"):
                module = "methods.separated.prior_learn"
            else:
                module = "common.gp_prior_learn." + gp_module
        elif module == "wingrock" or module.startswith("wingrock."):
            module = "models." + module
        elif module.split(".")[0] in ("utils", "data", "res", "learner"):
            module = "methods." + self.method + "." + module
        return super().find_class(module, name)


def load_legacy(stream, method):
    return LegacyUnpickler(stream, method).load()

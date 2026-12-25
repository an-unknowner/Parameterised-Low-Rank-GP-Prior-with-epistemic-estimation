from . import main, learner, res


def build_config():
    return main.build_args([])


def train(cfg):
    trainer = learner.Train(cfg)
    trainer.run()
    return trainer


def predictor(cfg):
    result = learner.Predict(cfg)
    result.model.to(cfg.device)
    result.model.eval()
    return result


def predict(cfg):
    return predictor(cfg).traj_identify_predict_after_t0(
        cfg.trajectory_id,
        t1=cfg.identify_start,
        t2=cfg.identify_end,
        data="test",
        flag_compare=False,
    )


def plot(cfg):
    model = predictor(cfg)
    result = model.traj_identify_predict_after_t0(
        cfg.trajectory_id,
        t1=cfg.identify_start,
        t2=cfg.identify_end,
        data="test",
        flag_compare=False,
    )
    model.plot_traj_identify_single(result)
    res.plot_traj_epistemic_gmm(
        model.traj_epistemic_gmm(cfg.trajectory_id, data="test", n_samples=cfg.n_samples)
    )


def epistemic(cfg):
    return predictor(cfg).traj_epistemic_gmm(
        cfg.trajectory_id, data="test", n_samples=cfg.n_samples
    )

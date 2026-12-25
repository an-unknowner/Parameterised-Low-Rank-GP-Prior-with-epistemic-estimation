def generate(cfg, method):
    """Save train/test x,y,yn: (n_trajectories,n_steps,dx/dy).
    Add t and physical metadata needed by your evaluation.
    Normalization must use training data only.
    """
    raise NotImplementedError("Implement dynamics and dataset generation")

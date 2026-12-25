"""Online EM for the mixing probabilities of GP hyperposterior particles."""
import numpy as np
from scipy.special import logsumexp


class OnlineEMWeights:
    """Maintain independent mixture probabilities for each test trajectory."""

    def __init__(self, particles, trajectories):
        self.log_weights = np.full((particles, trajectories), -np.log(particles))
        self.count = 0

    @property
    def probabilities(self):
        return np.exp(self.log_weights)

    def update(self, residual, variance):
        """Average responsibilities using the pre-observation GP predictions."""
        log_joint = self.log_weights - 0.5 * (
            np.log(variance) + residual**2 / variance
        )
        log_responsibility = log_joint - logsumexp(log_joint, axis=0)
        if self.count:
            self.log_weights = np.logaddexp(
                np.log(self.count) + self.log_weights, log_responsibility
            ) - np.log(self.count + 1)
        else:
            self.log_weights = log_responsibility
        self.count += 1

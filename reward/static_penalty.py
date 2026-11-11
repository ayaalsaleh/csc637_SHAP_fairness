"""Static fairness penalty (plan section 13.2, decision D4).

F_static = -beta_s * w_k for every late message of class k (delivered after
tau_max or not delivered at all), 0 for on-time messages. Fixed class weights
w = (Informative 0.25, Alert 0.5, Urgent 1.0); no feature condition and no
(1 - q_k) factor, so it is a predefined penalty, different from ablation V1.
"""


class StaticPenalty:
    def __init__(self, beta, weights):
        self.beta = float(beta)
        self.weights = dict(weights)

    @classmethod
    def from_config(cls, cfg, beta=None):
        """beta from --beta if given, else config static_penalty.beta (plan section 13.2)."""
        c = cfg["static_penalty"]
        return cls(c["beta"] if beta is None else beta, c["weights"])

    def __call__(self, rec, scenario=None):
        # late = not on time: env's on_time is (delivered and latency < tau_max)
        if rec["on_time"]:
            return 0.0
        return -self.beta * self.weights[rec["class"]]

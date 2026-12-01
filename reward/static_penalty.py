"""Static fairness penalty baseline.

F_static = -beta * w_k for every late message of class k (delivered after tau_max or not
delivered at all), 0 for on-time messages, with fixed class weights
w = (Informative 0.25, Alert 0.5, Urgent 1.0).
"""


class StaticPenalty:
    def __init__(self, beta, weights):
        self.beta = float(beta)
        self.weights = dict(weights)

    @classmethod
    def from_config(cls, cfg, beta=None):
        """beta from --beta if given, else config static_penalty.beta."""
        c = cfg["static_penalty"]
        return cls(c["beta"] if beta is None else beta, c["weights"])

    def __call__(self, rec, scenario=None):
        # late = not on time: the env's on_time is (delivered and latency < tau_max)
        if rec["on_time"]:
            return 0.0
        return -self.beta * self.weights[rec["class"]]

"""Model-specific residual forecasting; numerical formulas retained from the supplied source."""

import math
from holtseer.cache import CacheState


class CacheManager(CacheState):
    def __init__(self, **kwargs):
        super().__init__(modes=("txt", "img"), separate_cfg=True, **kwargs)

    def update_cache(self, mode, input, output):
        difference_distance = self.current_step - self.last_compute_step
        updated_taylor_factors = {}
        updated_taylor_factors[0] = output - input
        hidden_states_featurename = "hidden_states_residual"
        taylor_featurename = "taylor_factors"
        if self.use_cfg == True:
            hidden_states_featurename = "neg_hidden_states_residual"
            taylor_featurename = "neg_taylor_factors"
        if self.approximate_method == "taylor":
            for i in range(self.order):
                if self.cache_dic[taylor_featurename][mode].get(i, None) is not None:
                    updated_taylor_factors[i + 1] = (
                        updated_taylor_factors[i] - self.cache_dic[taylor_featurename][mode][i]
                    ) / difference_distance
                else:
                    break
            self.cache_dic[taylor_featurename][mode] = updated_taylor_factors
        self.cache_dic[hidden_states_featurename][mode].append(updated_taylor_factors[0])

    def approximate(self, mode):
        if self.approximate_method == "reuse":
            return self.reuse(mode)
        elif self.approximate_method == "taylor":
            return self.taylor_approximate(mode)
        elif self.approximate_method == "holt":
            return self.holt_approximate(mode)
        else:
            raise ValueError("current supported methods : reuse, taylor, exponential, holt")

    def reuse(self, mode):
        hidden_states_featurename = "hidden_states_residual"
        if self.use_cfg == True:
            hidden_states_featurename = "neg_hidden_states_residual"
        return self.cache_dic[hidden_states_featurename][mode][-1]

    def taylor_approximate(self, mode):
        taylor_featurename = "taylor_factors"
        if self.use_cfg == True:
            taylor_featurename = "neg_taylor_factors"
        x = self.current_step - self.last_compute_step
        output = 0
        for i in range(len(self.cache_dic[taylor_featurename][mode])):
            output += 1 / math.factorial(i) * self.cache_dic[taylor_featurename][mode][i] * x**i
        return output

    def holt_approximate(self, mode):
        hidden_states_featurename = "hidden_states_residual"
        if self.use_cfg == True:
            hidden_states_featurename = "neg_hidden_states_residual"
        history = self.cache_dic[hidden_states_featurename][mode]
        if min(len(history), self.cache_window) == 1:
            level = [history[-1]]
            trend = [0]
        else:
            level = [history[0]]
            trend = [(history[-1] - history[0]) / (self.cache_window - 1)]
            for t in range(1, min(len(history), self.cache_window)):
                new_level = self.alpha * history[t] + (1 - self.alpha) * (
                    level[t - 1] + trend[t - 1]
                )
                level.append(new_level)
                new_trend = self.beta * (level[t] - level[t - 1]) + (1 - self.beta) * trend[t - 1]
                trend.append(new_trend)
        output = level[-1] + self.gamma * trend[-1]
        self.cache_dic[hidden_states_featurename][mode].append(output)
        return output

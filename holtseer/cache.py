# SPDX-License-Identifier: Apache-2.0
"""Cache lifecycle and refresh scheduling shared by the model adapters."""

import math
from collections import deque


class CacheState:
    def __init__(
        self,
        *,
        modes,
        separate_cfg=False,
        order=1,
        cache_window=3,
        alpha=0.8,
        beta=0.3,
        gamma=0.3,
        approximate_method="holt",
        Fn=1,
        Bn=0,
        max_warmup_steps=6,
        warmup_interval=2,
        N=10,
        num_inference_steps=50,
        steps_computation_mask=None,
    ):
        for name, value, minimum in (
            ("N", N, 1),
            ("cache_window", cache_window, 1),
            ("order", order, 0),
            ("Fn", Fn, 0),
            ("Bn", Bn, 0),
            ("max_warmup_steps", max_warmup_steps, 0),
            ("warmup_interval", warmup_interval, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
            setattr(self, name, value)
        if approximate_method not in {"holt", "reuse", "taylor"}:
            raise ValueError("approximate_method must be holt, reuse, or taylor")
        for name, value in (("alpha", alpha), ("beta", beta), ("gamma", gamma)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            if name != "gamma" and value > 1:
                raise ValueError(f"{name} must be <= 1")
            setattr(self, name, value)
        self.modes = tuple(modes)
        self.separate_cfg = separate_cfg
        self.approximate_method = approximate_method
        self._initial_mask = (
            None if steps_computation_mask is None else tuple(steps_computation_mask)
        )
        self.max_continuous_cache_steps = N - 1
        self.reset(num_inference_steps)

    def reset(self, num_inference_steps=None):
        steps = num_inference_steps if num_inference_steps is not None else self.num_inference_steps
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("num_inference_steps must be a positive integer")
        self.num_inference_steps = steps
        if self._initial_mask is None:
            self.steps_computation_mask = [0] * steps
            for i in range(0, min(steps, self.max_warmup_steps), self.warmup_interval):
                self.steps_computation_mask[i] = 1
            self.steps_computation_mask[0] = 1
        else:
            if len(self._initial_mask) != steps or any(v not in (0, 1) for v in self._initial_mask):
                raise ValueError(
                    "steps_computation_mask must have one 0/1 entry per denoising step"
                )
            if self._initial_mask[0] != 1:
                raise ValueError("The first denoising step must compute a cache")
            self.steps_computation_mask = list(self._initial_mask)
        maxlen = {"reuse": 1, "taylor": self.order + 1, "holt": self.cache_window}[
            self.approximate_method
        ]
        self.cache_dic = {
            "hidden_states_residual": {m: deque(maxlen=maxlen) for m in self.modes},
            "taylor_factors": {m: {} for m in self.modes},
        }
        if self.separate_cfg:
            self.cache_dic.update(
                {
                    "neg_hidden_states_residual": {m: deque(maxlen=maxlen) for m in self.modes},
                    "neg_taylor_factors": {m: {} for m in self.modes},
                }
            )
        self.current_step = self.last_compute_step = self.continuous_cache_steps = 0
        self.accelerate = self.use_cfg = False
        self.last_output = None
        self.vector_field = []
        self.summary = {"compute_step": []}
        self._step_open = False

    def begin_step(self):
        if self._step_open:
            raise RuntimeError("Call end_step before beginning another denoising step")
        if self.current_step >= self.num_inference_steps:
            raise RuntimeError("Cache exhausted; reset it before generating another sample")
        full = self.N == 1 or bool(self.steps_computation_mask[self.current_step])
        if full:
            self.steps_computation_mask[self.current_step] = 1
            self.continuous_cache_steps = 0
            self.summary["compute_step"].append(self.current_step)
        else:
            self.continuous_cache_steps += 1
            if self.continuous_cache_steps >= self.max_continuous_cache_steps:
                if self.current_step + 1 < self.num_inference_steps:
                    self.steps_computation_mask[self.current_step + 1] = 1
        self.accelerate = not full
        self._step_open = True
        return self.accelerate

    def end_step(self):
        if not self._step_open:
            raise RuntimeError("Call begin_step before end_step")
        if not self.accelerate:
            self.last_compute_step = self.current_step
        self.current_step += 1
        self._step_open = False

    def validate_blocks(self, double_blocks, single_blocks=None):
        if not 0 <= self.Fn < double_blocks:
            raise ValueError(f"Fn must be in [0, {double_blocks - 1}]")
        maximum = double_blocks - self.Fn - 1 if single_blocks is None else single_blocks
        if not 0 <= self.Bn <= maximum:
            raise ValueError(f"Bn must be in [0, {maximum}] for this cache boundary")

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online estimate of how long a layer-wise CPU->GPU load stalls its step."""

import numpy as np


def prefill_work(num_new_tokens: int, context_len: int) -> tuple[int, float]:
    """Cost features of computing `num_new_tokens` after `context_len` tokens.

    Returns (tokens, attention work): the new tokens attend to the context
    and, on average, to half of each other.
    """
    return num_new_tokens, num_new_tokens * (context_len + num_new_tokens / 2)


class LayerwiseCostModel:
    """Exposed (not hidden) time of a layer-wise load.

    A layer-wise load overlaps the forward pass of its step, so it only stalls
    the step by the time it outlasts that forward pass:

        exposed = load_bytes / bandwidth - forward_time(tokens, attention work)

    plus the bytes the forward pass cannot overlap at all (`fixed_bytes`, e.g.
    recurrent state the step waits for before it starts).

    The bandwidth is a byte-weighted moving average of the measured loads. The
    forward time is a least-squares fit, with exponential forgetting, of the
    measured forward time of steps that compute prefill tokens:

        forward_time = c + a * tokens + b * attention work

    Until both have data, a load is assumed to hide `warm_start_hidden_bytes`
    per new token (the fixed `layerwise_hide_ratio`).
    """

    # Steps observed before the forward-time fit is trusted.
    MIN_STEPS = 8

    def __init__(
        self,
        warm_start_hidden_bytes: float,
        step_decay: float = 0.98,
        load_decay: float = 0.8,
    ):
        self.warm_start_hidden_bytes = warm_start_hidden_bytes
        self.step_decay = step_decay
        self.load_decay = load_decay
        self._load_bytes = 0.0
        self._load_time = 0.0
        # Decayed normal equations of the fit, features scaled to O(1).
        self._xtx = np.zeros((3, 3))
        self._xty = np.zeros(3)
        self._num_steps = 0
        # (c, a, b) in seconds, per token and per attention work unit.
        self.coef: np.ndarray | None = None

    @staticmethod
    def _features(num_tokens: float, attn_work: float) -> np.ndarray:
        return np.array([1.0, num_tokens * 1e-3, attn_work * 1e-6])

    @property
    def bandwidth(self) -> float | None:
        """Load bandwidth in bytes/s, None before any load was measured."""
        if self._load_time <= 0:
            return None
        return self._load_bytes / self._load_time

    def describe(self) -> str:
        bandwidth = self.bandwidth
        parts = [
            "bandwidth=" + ("?" if bandwidth is None else f"{bandwidth / 1e9:.2f} GB/s")
        ]
        if self.coef is not None:
            c, a, b = self.coef * 1e3
            parts.append(
                f"forward_ms={c:.2f} + {a:.2f}/1k tokens + {b:.3f}/1M attention"
            )
        return ", ".join(parts)

    def observe_load(self, num_bytes: int, seconds: float) -> None:
        if num_bytes <= 0 or seconds <= 0:
            return
        self._load_bytes = self.load_decay * self._load_bytes + num_bytes
        self._load_time = self.load_decay * self._load_time + seconds

    def observe_step(self, num_tokens: int, attn_work: float, seconds: float) -> None:
        x = self._features(num_tokens, attn_work)
        self._xtx = self.step_decay * self._xtx + np.outer(x, x)
        self._xty = self.step_decay * self._xty + x * seconds
        self._num_steps += 1
        if self._num_steps >= self.MIN_STEPS:
            # Minimum-norm solution while the steps do not pin all three.
            self.coef = np.linalg.lstsq(self._xtx, self._xty, rcond=None)[0]

    def forward_seconds(self, num_tokens: int, attn_work: float) -> float | None:
        if self.coef is None:
            return None
        return max(0.0, float(self._features(num_tokens, attn_work) @ self.coef))

    def exposed(
        self,
        num_bytes: int,
        num_new_tokens: int,
        context_len: int,
        fixed_bytes: int = 0,
    ) -> tuple[int, float | None]:
        """(exposed bytes, exposed seconds) of loading `num_bytes` while the
        step computes `num_new_tokens` after `context_len` tokens, after first
        loading `fixed_bytes` that the step waits for before it starts.
        Seconds are None while the bandwidth is unknown."""
        bandwidth = self.bandwidth
        forward = self.forward_seconds(*prefill_work(num_new_tokens, context_len))
        if bandwidth is None or forward is None:
            hidden = num_new_tokens * self.warm_start_hidden_bytes
            exposed_bytes = max(0, int(num_bytes - hidden)) + fixed_bytes
            if bandwidth is None:
                return exposed_bytes, None
            return exposed_bytes, exposed_bytes / bandwidth
        exposed_seconds = max(0.0, num_bytes / bandwidth - forward)
        exposed_seconds += fixed_bytes / bandwidth
        return int(exposed_seconds * bandwidth), exposed_seconds

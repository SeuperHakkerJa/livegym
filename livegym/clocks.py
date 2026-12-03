"""Clock modes controlling how environment time advances while a program runs.

- Paused:  Thinking is free; time moves only when every program waits.
           Reproduces standard synchronous `env.step` benchmarks.
- Charged: Thinking costs environment time (measured compute and/or LLM calls).
           Envs still step in lockstep, enabling batched, reproducible runs.
- Wall:    Environment ticks on the real wall clock (for real robots and demos).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Union


@dataclass(frozen=True)
class Measured:
    """Charge an LLM call its real round-trip latency multiplied by `scale`."""

    scale: float = 1.0

    def charge(self, latency_s: float, output_tokens: int) -> float:
        return self.scale * latency_s


@dataclass(frozen=True)
class TokenRate:
    """Charge an LLM call a deterministic cost: `overhead_s + output_tokens / tokens_per_s`."""

    tokens_per_s: float = 50.0
    overhead_s: float = 0.5

    def charge(self, latency_s: float, output_tokens: int) -> float:
        return self.overhead_s + output_tokens / self.tokens_per_s


LLMCharge = Union[Measured, TokenRate, None]


@dataclass(frozen=True)
class Paused:
    """Thinking is free; env time advances only when every program is waiting."""

    name: str = field(default="paused", init=False)
    compute: Literal["none"] = field(default="none", init=False)
    compute_scale: float = field(default=0.0, init=False)
    llm: LLMCharge = field(default=None, init=False)


@dataclass(frozen=True)
class Charged:
    """Thinking costs environment time.

    Args:
        compute: How to bill local work between two SDK calls:
            - "wall": elapsed wall time (includes GPU work; noisy under load)
            - "cpu":  process-tree CPU time (sums across cores)
            - "none": only LLM calls are billed (reproducible with TokenRate)
        compute_scale: Multiplier applied to measured compute time.
        llm: LLM charging policy (`Measured()`, `TokenRate(...)`, or `None`).
    """

    compute: Literal["wall", "cpu", "none"] = "wall"
    compute_scale: float = 1.0
    llm: LLMCharge = field(default_factory=Measured)
    name: str = field(default="charged", init=False)


@dataclass(frozen=True)
class Wall:
    """Tick the environment on the real clock, slowed by `slowdown`."""

    slowdown: float = 1.0
    name: str = field(default="wall", init=False)
    compute: Literal["none"] = field(default="none", init=False)
    compute_scale: float = field(default=0.0, init=False)
    llm: LLMCharge = field(default=None, init=False)


Clock = Union[Paused, Charged, Wall]


def parse_clock(spec: Union[str, Clock, None]) -> Clock:
    """Parse a Clock instance or string (`paused`, `charged`, `charged-cpu`, `charged-tokens`, `wall[:k]`)."""
    if spec is None:
        return Charged()
    if not isinstance(spec, str):
        return spec

    s = spec.strip().lower()
    if s == "paused":
        return Paused()
    if s == "charged":
        return Charged()
    if s == "charged-cpu":
        return Charged(compute="cpu")
    if s in ("charged-tokens", "tokens"):
        return Charged(compute="none", llm=TokenRate())
    if s.startswith("wall"):
        _, _, factor = s.partition(":")
        return Wall(slowdown=float(factor) if factor else 1.0)
    raise ValueError(f"unknown clock {spec!r}")

"""Program-side SDK: RobotTerminal is a program's handle on the environment.

    import livegym

    rt = livegym.connect()  # reads LIVEGYM_ENDPOINT / LIVEGYM_SLOT
    while not rt.over:
        obs = rt.observe()
        rt.act(plan(obs.data))
        rt.wait(new_obs=True)

In Charged mode, work done between calls is billed to the program's virtual
clock while the world executes queued actions (or the hold rule).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import zmq

from . import PROTOCOL_VERSION
from .codec import pack, unpack


class LivegymError(RuntimeError):
    """Raised when the runtime rejects a request or times out."""


@dataclass
class Observation:
    t: float        # env time when the observation was taken
    tick: int
    data: Any       # single obs, or {agent: obs} when controlling multiple agents


@dataclass
class Ack:
    starts_at: Optional[float]  # env time the first accepted row runs
    accepted_ticks: int
    dropped_ticks: int          # rows scheduled in the past (program was too slow)


@dataclass
class Message:
    sender: str
    topic: str
    t_sent: float
    t_delivered: float
    payload: Any


class RobotTerminal:
    """ZeroMQ REQ client speaking the livegym protocol."""

    def __init__(
        self,
        endpoint: Optional[str] = None,
        slot: Optional[str] = None,
        timeout_s: Optional[float] = None,
    ):
        self.endpoint = endpoint or os.environ.get("LIVEGYM_ENDPOINT")
        if not self.endpoint:
            raise LivegymError("no endpoint: set LIVEGYM_ENDPOINT or pass endpoint=")
        slot = slot or os.environ.get("LIVEGYM_SLOT")
        timeout = timeout_s or float(os.environ.get("LIVEGYM_TIMEOUT", "3600"))
        self.timeout_ms = int(1000 * timeout)

        self._ctx = zmq.Context.instance()
        self._sock = self._ctx.socket(zmq.REQ)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.connect(self.endpoint)

        self.over = False
        self.over_reason = ""
        self._now = 0.0
        self._last_obs: Optional[Observation] = None

        reply = self._call({
            "op": "hello",
            "slot": slot,
            "pid": os.getpid(),
            "version": PROTOCOL_VERSION,
        })
        self.spec: Dict[str, Any] = reply["spec"]

        # Point LLM SDKs at the charging proxy even for manually started programs.
        for k, v in (reply.get("env") or {}).items():
            os.environ.setdefault(k, v)

        self._shapes = {a: _action_shape(s) for a, s in self.spec["action_space"].items()}

    def _call(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        self._sock.send(pack(msg))
        if not self._sock.poll(self.timeout_ms):
            raise LivegymError(f"runtime did not answer {msg.get('op')!r} within {self.timeout_ms / 1000:.0f}s")
        reply = unpack(self._sock.recv())
        if "error" in reply:
            raise LivegymError(reply["error"])
        self._now = reply.get("now", self._now)
        if reply.get("over"):
            self.over = True
            self.over_reason = reply.get("reason", self.over_reason)
        return reply

    def observe(self) -> Observation:
        """Return the latest observation without waiting for the world."""
        if self.over:
            return self._last_obs or Observation(self._now, -1, None)
        reply = self._call({"op": "observe"})
        if "obs" in reply:
            self._last_obs = Observation(reply["t"], reply["tick"], reply["obs"])
        return self._last_obs or Observation(self._now, -1, None)

    def act(
        self,
        chunk: Any,
        t0: Optional[float] = None,
        mode: str = "replace",
        dt: Optional[float] = None,
        robot: Optional[str] = None,
    ) -> Ack:
        """Queue one action or a sequence of timed action rows."""
        if self.over:
            return Ack(None, 0, 0)
        robot = robot or self.spec["controls"][0]
        rows = self._as_rows(chunk, robot)
        reply = self._call({
            "op": "act",
            "chunk": rows,
            "t0": t0,
            "mode": mode,
            "dt": dt,
            "robot": robot,
        })
        return Ack(
            starts_at=reply.get("starts_at"),
            accepted_ticks=reply.get("accepted_ticks", 0),
            dropped_ticks=reply.get("dropped_ticks", 0),
        )

    def wait(
        self,
        until: Optional[float] = None,
        new_obs: bool = False,
        new_msg: bool = False,
    ) -> float:
        """Yield control until `until`, the next observation, or a message arrives."""
        if self.over:
            return self._now
        self._call({"op": "wait", "until": until, "new_obs": new_obs, "new_msg": new_msg})
        return self._now

    def now(self) -> float:
        """Return this program's current env time (including charged work)."""
        if self.over:
            return self._now
        return self._call({"op": "now"})["now"]

    def send(self, to: str, payload: Any, topic: str = "") -> float:
        """Send a message to a peer (or '*' for broadcast). Returns delivery time."""
        if self.over:
            return self._now
        reply = self._call({"op": "send", "to": to, "payload": payload, "topic": topic})
        return reply["delivers_at"]

    def recv(self) -> List[Message]:
        """Return messages delivered so far without waiting."""
        if self.over:
            return []
        reply = self._call({"op": "recv"})
        return [
            Message(m["from"], m["topic"], m["t_sent"], m["t_delivered"], m["payload"])
            for m in reply.get("messages", [])
        ]

    def finish(self, reason: str = "") -> None:
        """Declare this program finished; the episode ends once all peers finish."""
        if not self.over:
            self._call({"op": "finish", "reason": reason})
        self.over = True

    def close(self) -> None:
        self._sock.close(0)

    def __enter__(self) -> "RobotTerminal":
        return self

    def __exit__(self, *exc: Any) -> None:
        try:
            if exc[0] is None:
                self.finish()
        finally:
            self.close()

    def loop(self, policy: Callable[[Any], Any]) -> None:
        """Run a standard `obs -> action` policy (one action per tick)."""
        while not self.over:
            obs = self.observe()
            if self.over:
                break
            self.act(policy(obs.data))
            self.wait(new_obs=True)

    def _as_rows(self, chunk: Any, robot: str) -> list:
        shape = self._shapes.get(robot)
        if isinstance(chunk, (dict, tuple)) or shape is None:
            return [chunk] if not isinstance(chunk, list) else chunk
        arr = np.asarray(chunk)
        if arr.ndim == len(shape):
            return [arr]
        if arr.ndim == len(shape) + 1:
            return list(arr)
        raise LivegymError(
            f"action for {robot!r} should have shape {tuple(shape)} or (T, *{tuple(shape)}), got {arr.shape}"
        )


def _action_shape(desc: Dict[str, Any]) -> Optional[tuple]:
    kind = desc.get("type")
    if kind in ("box", "multi_binary"):
        return tuple(desc["shape"])
    if kind == "discrete":
        return ()
    if kind == "multi_discrete":
        return (len(desc["nvec"]),)
    return None


def connect(
    endpoint: Optional[str] = None,
    slot: Optional[str] = None,
    timeout_s: Optional[float] = None,
) -> RobotTerminal:
    """Connect this program to the runtime and return a RobotTerminal."""
    return RobotTerminal(endpoint, slot, timeout_s)
